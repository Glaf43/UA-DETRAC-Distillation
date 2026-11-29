#!/usr/bin/env python3
"""
Call the deployed detector and measure latency per request (Cloud Run or local).

  # one image, save the annotated result
  python gcp/client.py --url https://detrac-detector-xxxx.run.app --image frame.jpg --annotate out.jpg

  # latency test: 200 requests from a folder of frames, 4 at a time
  python gcp/client.py --url https://… --image test_frames/ --n 200 --concurrency 4

  # service requires authentication (deployed without --allow-unauthenticated)
  python gcp/client.py --url https://… --image frame.jpg --auth

Client latency = full round trip (network + queueing + server work). The server's own
preprocess / inference / postprocess times are reported alongside, so you can see
where the time goes. Results are also written to --out as JSON.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def identity_token() -> str:
    """ID token for calling a private Cloud Run service (uses your gcloud login)."""
    cmd = "gcloud auth print-identity-token"
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"Could not get an identity token: {out.stderr.strip()}")
    return out.stdout.strip()


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser(description="Test the UA-DETRAC detector service")
    ap.add_argument("--url", required=True, help="Service base URL")
    ap.add_argument("--image", required=True, help="Image file or folder of images")
    ap.add_argument("--n", type=int, default=1, help="Number of requests")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--annotate", help="Save an annotated JPEG of the first image here")
    ap.add_argument("--auth", action="store_true", help="Send a gcloud identity token")
    ap.add_argument("--out", default="client_results.json")
    args = ap.parse_args()

    src = Path(args.image)
    paths = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
    if not paths:
        sys.exit(f"No images found at {src}")
    images = [(p.name, p.read_bytes()) for p in paths[:max(args.n, 1)]]
    base = args.url.rstrip("/")
    headers = {"Authorization": f"Bearer {identity_token()}"} if args.auth else {}
    session = requests.Session()
    session.headers.update(headers)

    t0 = time.perf_counter()
    health = session.get(f"{base}/health", timeout=300)  # first call may include a cold start
    cold_ms = (time.perf_counter() - t0) * 1000
    health.raise_for_status()
    print(f"Health: {health.json().get('status')} | model={health.json().get('model')} | "
          f"first response {cold_ms:.0f} ms (includes cold start if the service was idle)")

    if args.annotate:
        name, data = images[0]
        r = session.post(f"{base}/detect", params={"conf": args.conf, "annotate": "true"},
                         files={"file": (name, data, "image/jpeg")}, timeout=120)
        r.raise_for_status()
        Path(args.annotate).write_bytes(r.content)
        print(f"Annotated {name}: {r.headers.get('X-Detections')} detections -> {args.annotate}")

    def call(i: int) -> dict:
        name, data = images[i % len(images)]
        t = time.perf_counter()
        r = session.post(f"{base}/detect", params={"conf": args.conf},
                         files={"file": (name, data, "image/jpeg")}, timeout=120)
        ms = (time.perf_counter() - t) * 1000
        r.raise_for_status()
        body = r.json()
        return {"image": name, "client_ms": ms, "count": body["count"], **body["timing_ms"]}

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        t0 = time.perf_counter()
        results = list(pool.map(call, range(args.n)))
        wall = time.perf_counter() - t0

    client = [r["client_ms"] for r in results]
    server = [r["preprocess"] + r["inference"] + r["postprocess"] for r in results]
    summary = {
        "url": base, "requests": args.n, "concurrency": args.concurrency,
        "throughput_rps": round(args.n / wall, 2),
        "client_ms": {"median": round(statistics.median(client), 1), "p90": round(pct(client, 90), 1),
                      "p99": round(pct(client, 99), 1), "max": round(max(client), 1)},
        "server_ms": {"median": round(statistics.median(server), 1),
                      "inference_median": round(statistics.median(r["inference"] for r in results), 1)},
        "mean_detections": round(statistics.mean(r["count"] for r in results), 1),
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "requests": results}, indent=2))

    print(f"\n{args.n} requests, concurrency {args.concurrency}: {summary['throughput_rps']} req/s")
    c, s = summary["client_ms"], summary["server_ms"]
    print(f"  round trip  median {c['median']} ms | p90 {c['p90']} | p99 {c['p99']} | max {c['max']}")
    print(f"  server work median {s['median']} ms (model inference {s['inference_median']} ms)")
    print(f"  → network + queueing ≈ {c['median'] - s['median']:.0f} ms per request")
    print(f"  mean detections per image: {summary['mean_detections']}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
