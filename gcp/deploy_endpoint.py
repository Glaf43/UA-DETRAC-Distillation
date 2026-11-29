#!/usr/bin/env python3
"""
Serve a registered model on a Vertex AI endpoint (runs on your laptop).

Uses the model versions created by register_model.py and the same serving image as
Cloud Run (gcp/serve). Vertex AI copies the version's model/ folder into the container
(AIP_STORAGE_URI) and routes requests to /predict, health checks to /health.

Commands
  deploy     create the endpoint if needed and deploy a model version to it
  predict    send an image to the endpoint, print detections and latency
  list       show endpoints and what is deployed on them
  undeploy   remove deployed models (stops node billing); --delete also deletes the endpoint

Usage
  # deploy the default version (or --alias production / --version 3)
  python gcp/deploy_endpoint.py deploy --project PROJECT --machine-type n1-standard-4

  # canary: send 10% of traffic to the candidate version, keep 90% on the current one
  python gcp/deploy_endpoint.py deploy --project PROJECT --alias candidate --traffic 10

  python gcp/deploy_endpoint.py predict --project PROJECT --image frame.jpg --annotate out.jpg
  python gcp/deploy_endpoint.py undeploy --project PROJECT            # stop paying for nodes
  python gcp/deploy_endpoint.py undeploy --project PROJECT --delete   # also remove the endpoint

Billing: a deployed model keeps at least --min-replicas nodes running (and billing) even
with no traffic. Undeploy when you're done, or use Cloud Run, which scales to zero.
"""
from __future__ import annotations

import argparse
import base64
import json
import statistics
import sys
import time
from pathlib import Path

MAX_REQUEST_BYTES = 1_500_000  # shared public endpoints reject larger requests


def find_endpoint(aiplatform, name: str):
    found = aiplatform.Endpoint.list(filter=f'display_name="{name}"', order_by="create_time desc")
    return found[0] if found else None


def find_model(aiplatform, name: str, version: str | None):
    found = aiplatform.Model.list(filter=f'display_name="{name}"')
    if not found:
        sys.exit(f'No model named "{name}" in the registry — run register_model.py first.')
    # version can be a version number or an alias ("production", "candidate"); None = default
    return aiplatform.Model(model_name=found[0].resource_name, version=version)


def encode_image(path: Path) -> str:
    """Base64 JPEG small enough for the request limit (re-encodes / shrinks only if needed)."""
    data = path.read_bytes()
    if len(data) * 4 / 3 + 200 <= MAX_REQUEST_BYTES:
        return base64.b64encode(data).decode()
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"Could not read {path}")
    quality, scale = 90, 1.0
    while True:
        work = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale,
                                                   interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", work, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if len(buf) * 4 / 3 + 200 <= MAX_REQUEST_BYTES:
            if scale < 1.0:
                print(f"Note: image downscaled to {scale:.0%} to fit the 1.5 MB request limit "
                      "(boxes are in the downscaled image's pixels)")
            return base64.b64encode(buf.tobytes()).decode()
        if quality > 60:
            quality -= 10
        else:
            scale *= 0.8


def draw(path: Path, dets: list[dict], out: Path) -> None:
    import cv2
    img = cv2.imread(str(path))
    colors = [(255, 56, 56), (56, 56, 255), (31, 200, 31), (0, 200, 255)]
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        c = colors[d["class_id"] % len(colors)]
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        cv2.putText(img, f"{d['class']} {d['score']:.2f}", (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    cv2.imwrite(str(out), img)


# ----------------------------------------------------------------------------------
def cmd_deploy(aiplatform, args) -> None:
    model = find_model(aiplatform, args.model_name, args.version or args.alias)
    endpoint = find_endpoint(aiplatform, args.endpoint_name)
    if endpoint is None:
        print(f"Creating endpoint {args.endpoint_name} ...")
        endpoint = aiplatform.Endpoint.create(display_name=args.endpoint_name,
                                              labels={"project": "ua-detrac"})
    already = endpoint.list_models()
    traffic = 100 if not already else args.traffic
    print(f"Deploying {model.display_name} v{model.version_id} -> {endpoint.display_name} "
          f"({args.machine_type}, replicas {args.min_replicas}-{args.max_replicas}"
          f"{', Spot' if args.spot else ''}, {traffic}% of traffic). This usually takes 10-20 min.")
    kw = dict(endpoint=endpoint, deployed_model_display_name=f"{model.display_name}-v{model.version_id}",
              machine_type=args.machine_type, min_replica_count=args.min_replicas,
              max_replica_count=args.max_replicas, traffic_percentage=traffic,
              autoscaling_target_cpu_utilization=args.target_cpu, sync=True)
    if args.spot:
        kw["spot"] = True
    model.deploy(**kw)
    print(f"\nDeployed. Endpoint: {endpoint.resource_name}")
    print(f"Traffic split: {endpoint.traffic_split}")
    print(f"Test it: python gcp/deploy_endpoint.py predict --project {args.project} "
          f"--region {args.region} --endpoint-name {args.endpoint_name} --image frame.jpg")


def cmd_predict(aiplatform, args) -> None:
    endpoint = find_endpoint(aiplatform, args.endpoint_name)
    if endpoint is None:
        sys.exit(f'No endpoint named "{args.endpoint_name}".')
    path = Path(args.image)
    instance = {"b64": encode_image(path)}
    times, result = [], None
    for _ in range(args.n):
        t0 = time.perf_counter()
        resp = endpoint.predict(instances=[instance], parameters={"conf": args.conf})
        times.append((time.perf_counter() - t0) * 1000)
        result = resp.predictions[0]
    dets = result["detections"]
    print(f"{len(dets)} detections in {path.name} (served by deployed model {resp.deployed_model_id})")
    for d in dets[:args.show]:
        print(f"  {d['class']:<7} {d['score']:.2f}  box={d['box']}")
    if len(dets) > args.show:
        print(f"  ... {len(dets) - args.show} more")
    t = result["timing_ms"]
    print(f"\nRound trip: median {statistics.median(times):.0f} ms over {args.n} request(s)"
          f" (first {times[0]:.0f} ms) | server: pre {t['preprocess']} + model {t['inference']}"
          f" + post {t['postprocess']} ms")
    if args.annotate:
        draw(path, dets, Path(args.annotate))
        print(f"Annotated image -> {args.annotate}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2))


def cmd_list(aiplatform, args) -> None:
    endpoints = aiplatform.Endpoint.list(order_by="create_time desc")
    if not endpoints:
        print("No endpoints.")
    for ep in endpoints:
        print(f"{ep.display_name}  ({ep.resource_name})")
        models = ep.list_models()
        if not models:
            print("    nothing deployed (no node billing)")
        for m in models:
            res = m.dedicated_resources
            spec = res.machine_spec.machine_type if res else "?"
            reps = f"{res.min_replica_count}-{res.max_replica_count}" if res else "?"
            print(f"    {m.display_name}  id={m.id}  {spec} x{reps}  traffic={ep.traffic_split.get(m.id, 0)}%")


def cmd_undeploy(aiplatform, args) -> None:
    endpoint = find_endpoint(aiplatform, args.endpoint_name)
    if endpoint is None:
        sys.exit(f'No endpoint named "{args.endpoint_name}".')
    print(f"Undeploying all models from {endpoint.display_name} ...")
    endpoint.undeploy_all(sync=True)
    if args.delete:
        endpoint.delete(sync=True)
        print("Endpoint deleted.")
    else:
        print("Done. The empty endpoint costs nothing; redeploy with the deploy command.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Vertex AI endpoint for the UA-DETRAC detector")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project", required=True)
    common.add_argument("--region", default="us-central1")
    common.add_argument("--endpoint-name", default="ua-detrac-endpoint")

    d = sub.add_parser("deploy", parents=[common], help="Deploy a model version")
    d.add_argument("--model-name", default="ua-detrac-detector")
    d.add_argument("--version", help="Version number (default: the model's default version)")
    d.add_argument("--alias", help="Version alias, e.g. production or candidate")
    d.add_argument("--machine-type", default="n1-standard-4",
                   help="CPU machine; the serving image runs ONNX Runtime on CPU")
    d.add_argument("--min-replicas", type=int, default=1)
    d.add_argument("--max-replicas", type=int, default=2)
    d.add_argument("--target-cpu", type=int, default=60, help="Autoscale at this CPU %%")
    d.add_argument("--traffic", type=int, default=100,
                   help="Traffic %% for this version if the endpoint already serves another")
    d.add_argument("--spot", action="store_true", help="Spot nodes: cheaper, can be preempted")

    p = sub.add_parser("predict", parents=[common], help="Send an image")
    p.add_argument("--image", required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--n", type=int, default=1, help="Repeat to measure latency")
    p.add_argument("--show", type=int, default=10, help="Detections to print")
    p.add_argument("--annotate", help="Save the image with boxes drawn here")
    p.add_argument("--json", help="Save the raw prediction here")

    sub.add_parser("list", parents=[common], help="List endpoints")

    u = sub.add_parser("undeploy", parents=[common], help="Undeploy (and optionally delete)")
    u.add_argument("--delete", action="store_true")

    args = ap.parse_args()
    if args.cmd == "deploy" and args.version and args.alias:
        ap.error("use --version or --alias, not both")

    from google.cloud import aiplatform
    aiplatform.init(project=args.project, location=args.region)
    {"deploy": cmd_deploy, "predict": cmd_predict, "list": cmd_list,
     "undeploy": cmd_undeploy}[args.cmd](aiplatform, args)


if __name__ == "__main__":
    main()
