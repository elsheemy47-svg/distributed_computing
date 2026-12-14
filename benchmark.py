"""Phase 5: load-test the Ray Serve endpoint."""
import argparse, json, time, statistics
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000/")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--concurrency", type=int, default=32)
ap.add_argument("--replicas", type=int, default=0, help="label only")
ap.add_argument("--data", default="data/processed/test")
ap.add_argument("--out", default="results")
a = ap.parse_args()

texts = pd.read_parquet(a.data)["text"].sample(a.n, replace=True, random_state=1).tolist()


def call(t):
    s = time.perf_counter()
    requests.post(a.url, json={"review": t[:3000]}, timeout=60).raise_for_status()
    return time.perf_counter() - s


t0 = time.perf_counter()
with ThreadPoolExecutor(a.concurrency) as ex:
    lat = sorted(ex.map(call, texts))
total = time.perf_counter() - t0
res = {"replicas": a.replicas, "requests": a.n, "concurrency": a.concurrency,
       "mean_ms": round(statistics.mean(lat) * 1000, 1),
       "p95_ms": round(lat[int(0.95 * len(lat)) - 1] * 1000, 1),
       "throughput_rps": round(a.n / total, 1)}
json.dump(res, open(f"{a.out}/serve_r{a.replicas}.json", "w"), indent=2)
print(res)
