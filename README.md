# Distributed Movie Review Sentiment Pipeline

End-to-end pipeline on the IMDb Large Movie Review Dataset (aclImdb, 50k labeled reviews):

**PySpark** (clean + Parquet) → **TensorFlow** (`MultiWorkerMirroredStrategy`) → **Ray Serve** (replicated REST endpoint) → **benchmarks**.

```
aclImdb ──► spark_prep.py ──► Parquet ──► train_dist.py (N workers) ──► model.keras
                                                │                          │
                                           evaluate.py                 serve_ray.py ──► benchmark.py
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.9–3.11, Java 11/17 for Spark
pip install -r requirements.txt
scripts/download_data.sh
python src/spark_prep.py                  # phase 1
scripts/launch_local_workers.sh 2         # phase 2 (2 local worker processes)
python src/evaluate.py                    # phase 3
REPLICAS=2 python src/serve_ray.py        # phase 4 (new terminal)
curl -X POST localhost:8000/ -d '{"review":"a wonderful film"}'
scripts/bench_replicas.sh                 # phase 5 (1/2/4 replicas)
python src/plot_results.py                # phase 6
```
Or run everything: `scripts/run_all.sh`. Fast sanity check: `pytest -q` (tiny synthetic data).

## Metrics collected (`results/`)
| Stage | File | Metrics |
|---|---|---|
| Spark | `spark_metrics.json` | raw/clean record counts, class balance, elapsed time |
| TensorFlow | `train_w{N}.json` | epoch times, val accuracy per worker count |
| Model | `metrics.json` | accuracy, precision, recall, F1, confusion matrix |
| Ray | `serve_r{N}.json` | mean/p95 latency, throughput per replica count |

## Notes
- Workers are simulated as local processes unless you run on a real cluster, so speedup is limited. State this in your report.
- Seeds are fixed (42) and versions pinned in `requirements.txt`.
- `unsup/` reviews are ignored (unlabeled).
- TensorFlow is pinned to 2.15 (Keras 2) for stable multi-worker behaviour.
