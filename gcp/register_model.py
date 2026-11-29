#!/usr/bin/env python3
"""
Register a finished run in the Vertex AI Model Registry (runs on your laptop).

Uploads <run>/model/ (model.onnx, best.pt, metrics.json, run_info.json) as a model
version, served by the Cloud Run image (same container works on Vertex AI endpoints).
Test-set metrics from metrics.json go into the version description and labels, so
versions can be compared in the console. Runs with the same --display-name become
versions of one model; --alias tags a version (e.g. "production", "candidate").

Usage
  python gcp/register_model.py --project my-proj --artifact-uri gs://my-detrac/runs/yolo26s-baseline/model \
      --serving-image us-central1-docker.pkg.dev/my-proj/detrac/detrac-serve:v1 --display-name ua-detrac-detector

  # add the distilled student as a new version and mark it as the candidate
  python gcp/register_model.py ... --artifact-uri gs://my-detrac/runs/s-from-m/model --alias candidate
"""
from __future__ import annotations

import argparse
import json
import re


def read_json(uri: str) -> dict:
    from google.cloud import storage
    bucket, _, path = uri[5:].partition("/")
    blob = storage.Client().bucket(bucket).blob(path)
    return json.loads(blob.download_as_text()) if blob.exists() else {}


def label(v) -> str:
    """Vertex labels: lowercase, digits, '_' and '-', max 63 chars."""
    return re.sub(r"[^a-z0-9_-]", "-", str(v).lower())[:63]


def main() -> None:
    ap = argparse.ArgumentParser(description="Register a UA-DETRAC run in the Model Registry")
    ap.add_argument("--project", required=True)
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--artifact-uri", required=True, help="gs://…/runs/<name>/model")
    ap.add_argument("--serving-image", required=True, help="Serving image URI (gcp/serve)")
    ap.add_argument("--display-name", default="ua-detrac-detector")
    ap.add_argument("--alias", action="append", default=[], help="Version alias, repeatable")
    args = ap.parse_args()

    from google.cloud import aiplatform
    aiplatform.init(project=args.project, location=args.region)

    uri = args.artifact_uri.rstrip("/")
    info = read_json(f"{uri}/run_info.json")
    metrics = read_json(f"{uri}/metrics.json")
    overall = (metrics.get("results") or [{}])[0]
    agn = overall.get("agnostic") or {}

    desc_parts = [f"run={info.get('name', uri.split('/')[-2])}", f"mode={info.get('mode', '?')}",
                  f"model={info.get('model', '?')}"]
    if info.get("teacher"):
        desc_parts.append(f"teacher={info['teacher']}")
    for key, val in (("mAP50", overall.get("mAP50")), ("mAP70", overall.get("mAP70")),
                     ("mAP50_95", overall.get("mAP50_95")), ("AP70_agnostic", agn.get("AP70"))):
        if val is not None:
            desc_parts.append(f"{key}={val:.4f}")
    description = " | ".join(desc_parts)

    labels = {"project": "ua-detrac", "mode": label(info.get("mode", "unknown")),
              "base_model": label(info.get("model", "unknown"))}
    if agn.get("AP70") is not None:
        labels["ap70_agnostic"] = label(f"{agn['AP70']:.4f}".replace(".", "_"))

    existing = aiplatform.Model.list(filter=f'display_name="{args.display_name}"')
    parent = existing[0].resource_name if existing else None

    model = aiplatform.Model.upload(
        display_name=args.display_name,
        artifact_uri=uri,
        serving_container_image_uri=args.serving_image,
        serving_container_predict_route="/predict",
        serving_container_health_route="/health",
        serving_container_ports=[8080],
        parent_model=parent,
        is_default_version=True,
        version_aliases=args.alias or None,
        version_description=description,
        description="UA-DETRAC vehicle detector (Ultralytics YOLO26, ONNX Runtime CPU serving)",
        labels=labels,
    )
    print(f"Registered {model.resource_name} (version {model.version_id})")
    print(f"  {description}")
    print(f"Console: https://console.cloud.google.com/vertex-ai/models?project={args.project}")


if __name__ == "__main__":
    main()
