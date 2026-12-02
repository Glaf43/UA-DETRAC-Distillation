#!/usr/bin/env python3
"""
Submit a UA-DETRAC training or distillation job to Vertex AI (runs on your laptop).

The job runs gcp/train_entry.py inside the training image on a GPU VM (default:
g2-standard-8 + 1x NVIDIA L4) and writes everything under
gs://<bucket>/runs/<name>/ :  model/ (registered later), artifacts/, checkpoints/.

Usage
  pip install google-cloud-aiplatform
  gcloud auth application-default login

  # standard YOLO26-s baseline (train.py --backbone yolo --scale s)
  python gcp/submit_job.py --project my-proj --bucket gs://my-detrac --image us-central1-docker.pkg.dev/my-proj/detrac/detrac-train:v1 \
      --data-uri gs://my-detrac/data/yolo_detrac.tar --name yolo26s-baseline --scale s --epochs 50 --spot

  # DINOv3-backbone teacher, two-stage recipe (needs a Hugging Face token if the weights are gated)
  python gcp/submit_job.py ... --name l-dinov3 --backbone dinov3 --scale l --epochs1 30 --epochs2 50 --env HF_TOKEN=hf_xxx

  # distillation (teacher = best.pt of an earlier run)
  python gcp/submit_job.py ... --mode distill --name s-from-m --model yolo26s.pt \
      --teacher-uri gs://my-detrac/runs/yolo26m/model/best.pt --spot

  Anything after "--" goes to train.py / distill.py, e.g.  -- --cache ram --workers 6
"""
from __future__ import annotations

import argparse
import re
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit a UA-DETRAC job to Vertex AI")
    ap.add_argument("--project", required=True)
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--bucket", required=True, help="gs://bucket (staging + outputs)")
    ap.add_argument("--image", required=True, help="Training image URI in Artifact Registry")
    ap.add_argument("--data-uri", required=True, help="gs://…/yolo_detrac.tar")
    ap.add_argument("--name", required=True, help="Run name: outputs go to <bucket>/runs/<name>/")
    ap.add_argument("--mode", choices=["train", "distill"], default="train")
    ap.add_argument("--backbone", choices=["yolo", "dinov3"], default="yolo", help="train mode")
    ap.add_argument("--scale", choices=list("nsmlx"), default="s", help="train mode: model scale")
    ap.add_argument("--epochs1", type=int, help="DINOv3: frozen-ViT epochs")
    ap.add_argument("--epochs2", type=int, help="DINOv3: full fine-tune epochs")
    ap.add_argument("--model", default="yolo26s.pt", help="distill mode: student weights")
    ap.add_argument("--teacher-uri", help="Teacher best.pt (distill mode)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--machine-type", default="g2-standard-8", help="g2-standard-* = NVIDIA L4")
    ap.add_argument("--accelerator", default="NVIDIA_L4")
    ap.add_argument("--accelerator-count", type=int, default=1)
    ap.add_argument("--disk-gb", type=int, default=200, help="Boot disk (dataset is extracted here)")
    ap.add_argument("--spot", action="store_true", help="Spot VM: much cheaper, may be preempted "
                    "(the job resumes from its last checkpoint)")
    ap.add_argument("--flex-start", action="store_true",
                    help="Dynamic Workload Scheduler: queue the job until GPUs are free (fixes 'Resources are "
                         "insufficient in region'). Uses the PREEMPTIBLE GPU quota, but the VM is not preempted")
    ap.add_argument("--max-wait-hours", type=float, default=24,
                    help="--flex-start: give up if no GPU is free within this many hours (0 = wait indefinitely)")
    ap.add_argument("--benchmark", action="store_true", help="Also benchmark TensorRT/ONNX on the GPU")
    ap.add_argument("--timeout-hours", type=float, default=24)
    ap.add_argument("--service-account", help="Custom service account for the job (optional)")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="Environment variable for the job, repeatable (e.g. HF_TOKEN=...)")
    ap.add_argument("--wait", action="store_true", help="Block and stream status until the job ends")
    args, extra = ap.parse_known_args()
    extra = [a for a in extra if a != "--"]

    if args.mode == "distill" and not args.teacher_uri:
        ap.error("--teacher-uri is required with --mode distill")
    if not args.bucket.startswith("gs://"):
        ap.error("--bucket must start with gs://")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", args.name):
        ap.error("--name: lowercase letters, digits, '-' or '_' (max 63 chars)")

    from google.cloud import aiplatform
    from google.cloud.aiplatform.compat.types import custom_job as custom_job_types

    bucket = args.bucket.rstrip("/")
    base_output = f"{bucket}/runs/{args.name}"
    container_args = ["--mode", args.mode, "--data-uri", args.data_uri, "--imgsz", str(args.imgsz),
                      "--epochs", str(args.epochs), "--name", args.name]
    if args.mode == "train":
        container_args += ["--backbone", args.backbone, "--scale", args.scale]
        if args.epochs1 is not None:
            container_args += ["--epochs1", str(args.epochs1)]
        if args.epochs2 is not None:
            container_args += ["--epochs2", str(args.epochs2)]
    else:
        container_args += ["--model", args.model]
    if args.teacher_uri:
        container_args += ["--teacher-uri", args.teacher_uri]
    if args.batch:
        container_args += ["--batch", str(args.batch)]
    if args.benchmark:
        container_args += ["--benchmark"]
    if extra:
        container_args += ["--", *extra]

    env = [{"name": "IMAGE_URI", "value": args.image}]
    for kv in args.env:
        if "=" not in kv:
            ap.error(f"--env expects KEY=VALUE, got {kv!r}")
        k, v = kv.split("=", 1)
        env.append({"name": k, "value": v})

    worker_pool_specs = [{
        "machine_spec": {"machine_type": args.machine_type,
                         "accelerator_type": args.accelerator,
                         "accelerator_count": args.accelerator_count},
        "replica_count": 1,
        "disk_spec": {"boot_disk_type": "pd-ssd", "boot_disk_size_gb": args.disk_gb},
        "container_spec": {"image_uri": args.image, "args": container_args,
                           "env": env},
    }]

    aiplatform.init(project=args.project, location=args.region, staging_bucket=bucket)
    job = aiplatform.CustomJob(
        display_name=f"detrac-{args.name}",
        worker_pool_specs=worker_pool_specs,
        base_output_dir=base_output,
        labels={"project": "ua-detrac", "mode": args.mode,
                "model": re.sub(r"[^a-z0-9_-]", "-", (f"yolo26{args.scale}-{args.backbone}"
                                if args.mode == "train" else args.model).lower())[:63]},
    )
    run_kw = dict(timeout=int(args.timeout_hours * 3600),
                  restart_job_on_worker_restart=True)  # restart (and resume) after preemption
    if args.service_account:
        run_kw["service_account"] = args.service_account
    if args.spot and args.flex_start:
        ap.error("use either --spot or --flex-start, not both")
    if args.spot:
        run_kw["scheduling_strategy"] = custom_job_types.Scheduling.Strategy.SPOT
    if args.flex_start:
        run_kw["scheduling_strategy"] = custom_job_types.Scheduling.Strategy.FLEX_START
        run_kw["max_wait_duration"] = int(args.max_wait_hours * 3600)  # seconds

    print(f"Submitting detrac-{args.name}: {args.machine_type} + {args.accelerator_count}x "
          f"{args.accelerator}{' (Spot)' if args.spot else ''}{' (flex-start: queued until a GPU is free)' if args.flex_start else ''}")
    print(f"  outputs -> {base_output}/")
    print(f"  args    -> {' '.join(container_args)}")
    if len(env) > 1:
        print(f"  env     -> {', '.join(e['name'] for e in env[1:])} (values not shown)")
    if args.wait:
        job.run(sync=True, **run_kw)  # blocks, printing state changes
    else:
        job.submit(**run_kw)  # returns once the job is created

    print(f"\nJob: {job.resource_name}")
    print(f"Console: https://console.cloud.google.com/vertex-ai/training/custom-jobs?project={args.project}")
    print(f"Logs:    gcloud ai custom-jobs stream-logs {job.resource_name.split('/')[-1]} "
          f"--region={args.region}")
    print(f"When it succeeds, register the model:\n"
          f"  python gcp/register_model.py --project {args.project} --region {args.region} "
          f"--artifact-uri {base_output}/model --serving-image <SERVE_IMAGE> --display-name ua-detrac-detector")
    if args.wait:
        print(f"\nFinal state: {job.state}")
        sys.exit(0 if job.state.name == "JOB_STATE_SUCCEEDED" else 1)


if __name__ == "__main__":
    main()
