# Distributed Movie Review Sentiment Analysis Pipeline

An end-to-end machine learning pipeline that classifies IMDb movie reviews as **positive** or **negative**. The project combines distributed data processing, distributed model training, model deployment, and performance benchmarking.

## Project Overview

The pipeline uses the IMDb Large Movie Review Dataset (`aclImdb`, 50,000 labeled reviews) and follows this workflow:

```text
IMDb Dataset
     |
     v
PySpark: Data Processing
     |
     v
Processed Data (Parquet)
     |
     v
TensorFlow: Distributed Training
     |
     v
Trained Sentiment Model
     |-----------------------|
     v                       v
Model Evaluation        Ray Serve: REST API
                             |
                             v
                    Performance Benchmarking
                             |
                             v
                       Result Charts
```

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Apache PySpark | Data ingestion, cleaning, transformation, and partitioning |
| TensorFlow / Keras | Building and training the sentiment model |
| `MultiWorkerMirroredStrategy` | Multi-worker distributed training |
| Ray Serve | Deploying the model as an HTTP service |
| Pandas / PyArrow | Reading and writing Parquet data |
| Scikit-learn | Model evaluation metrics |
| Matplotlib | Performance visualization |
| Pytest | Automated smoke testing |
| GitHub Actions | Running tests on pushes and pull requests |

## Pipeline Stages

### 1. Data Processing — PySpark

**File:** `src/spark_prep.py`

The raw IMDb dataset contains `train` and `test` splits, each with `pos` and `neg` folders. The processing stage:

- Reads the review text files and extracts their split and sentiment label from the file paths.
- Encodes positive reviews as `1` and negative reviews as `0`.
- Removes HTML tags, converts text to lowercase, and cleans punctuation and whitespace.
- Removes empty reviews and duplicate reviews within each split.
- Writes the processed datasets in Parquet format.
- Saves record counts, class balance, partition count, and elapsed time to `results/spark_metrics.json`.

Output directories:

```text
data/processed/
├── train/
└── test/
```

### 2. Distributed Model Training — TensorFlow

**File:** `src/train_dist.py`

The model performs binary sentiment classification. Its default architecture is:

```text
Input review (text)
       |
TextVectorization
       |
Embedding
       |
GlobalAveragePooling1D
       |
Dense (64, ReLU)
       |
Dropout (0.4)
       |
Dense (1, Sigmoid)
       |
Positive-class probability
```

The script also supports an alternative `bilstm` architecture using a Bidirectional LSTM layer. It builds the vocabulary using training data, uses binary cross-entropy loss and the Adam optimizer, and supports early stopping.

When `TF_CONFIG` is provided, the script uses TensorFlow's `MultiWorkerMirroredStrategy`. The supplied launcher starts multiple worker processes on the **same machine**. This is a local multi-worker experiment, not a multi-machine cluster.

The default saved model path is `models/sentiment.keras`.

### 3. Model Evaluation

**File:** `src/evaluate.py`

The saved model is evaluated on the processed test set. The script calculates:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

It saves the metrics to `results/metrics.json` and exports a sample of misclassified reviews to `results/errors_sample.csv`.

### 4. Model Deployment — Ray Serve

**File:** `src/serve_ray.py`

Ray Serve loads the saved model and exposes it as an HTTP API at:

```text
http://127.0.0.1:8000
```

The number of serving replicas is controlled by the `REPLICAS` environment variable. The deployment also uses Ray Serve request batching.

**Prediction endpoint**

- Method: `POST`
- Path: `/`
- JSON request body:

```json
{
  "review": "This movie was amazing. I really enjoyed it."
}
```

Example response (illustrative only):

```json
{
  "label": "positive",
  "confidence": 0.95
}
```

**Health endpoint**

- Method: `POST`
- Path: `/health`

Example response:

```json
{
  "status": "ok"
}
```

### 5. Performance Benchmarking

**File:** `src/benchmark.py`

The benchmark sends concurrent prediction requests and records:

| Metric | Description |
|---|---|
| Mean latency | Average response time in milliseconds |
| P95 latency | Latency below which 95% of requests complete |
| Throughput | Number of requests processed per second |

The supplied replica benchmark tests 1, 2, and 4 replicas. Results are saved as JSON files in `results/`.

### 6. Visualization

**File:** `src/plot_results.py`

The script generates:

- `results/train_scaling.png` — mean epoch time versus worker count.
- `results/serve_scaling.png` — serving throughput versus replica count.

These charts help compare the configurations measured during the experiments.

## Repository Structure

```text
movie-review-pipeline/
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── results/
├── scripts/
│   ├── bench_replicas.sh
│   ├── download_data.sh
│   ├── launch_local_workers.sh
│   └── run_all.sh
├── src/
│   ├── benchmark.py
│   ├── evaluate.py
│   ├── plot_results.py
│   ├── serve_ray.py
│   ├── spark_prep.py
│   └── train_dist.py
├── tests/
│   ├── make_sample.py
│   └── test_smoke.py
├── requirements.txt
└── README.md
```

## Requirements

The dependency versions are specified in `requirements.txt`.

- Python **3.9–3.11**
- Java **11 or 17** for PySpark
- Linux, macOS, WSL, or another Bash-compatible environment for the supplied `.sh` scripts
- Sufficient CPU and memory for Spark and TensorFlow

### Installation

Run these commands from the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The shell scripts use Bash syntax. On Windows, run them from WSL or another compatible Bash environment. Ensure Java is installed and `JAVA_HOME` is configured before running Spark.

## Getting Started

Run each stage from the project root directory.

### 1. Download the IMDb dataset

```bash
bash scripts/download_data.sh
```

The dataset is downloaded and extracted to `data/raw/aclImdb/`.

### 2. Process the data

```bash
python src/spark_prep.py
```

Optional custom partition count:

```bash
python src/spark_prep.py --partitions 4
```

### 3. Train the model

Single-process training:

```bash
python src/train_dist.py --epochs 5
```

Launch two local workers:

```bash
bash scripts/launch_local_workers.sh 2
```

Pass additional training arguments if needed:

```bash
bash scripts/launch_local_workers.sh 2 --epochs 5 --arch pooling
```

Use the alternative Bidirectional LSTM architecture:

```bash
python src/train_dist.py --arch bilstm --epochs 5
```

### 4. Evaluate the model

```bash
python src/evaluate.py
```

Make sure the trained model and processed test data exist before running evaluation.

### 5. Start the prediction API

Start Ray Serve in a separate terminal:

```bash
REPLICAS=2 python src/serve_ray.py
```

On Windows PowerShell:

```powershell
$env:REPLICAS = "2"
python src/serve_ray.py
```

### 6. Test the API

With the API running, send a prediction request:

```bash
curl -X POST http://127.0.0.1:8000/ \
  -H "Content-Type: application/json" \
  -d '{"review":"This movie was fantastic and entertaining."}'
```

Check service health:

```bash
curl -X POST http://127.0.0.1:8000/health
```

### 7. Benchmark the API

Keep the API running in one terminal and run the benchmark in another:

```bash
python src/benchmark.py --replicas 2
```

Customize request count and concurrency:

```bash
python src/benchmark.py --n 500 --concurrency 16 --replicas 2
```

To run the supplied 1/2/4 replica benchmark:

```bash
bash scripts/bench_replicas.sh
```

### 8. Generate charts

```bash
python src/plot_results.py
```

## Run the Automated Tests

The smoke test creates a small synthetic IMDb-like dataset, so it does not require downloading the full dataset:

```bash
pytest -q
```

GitHub Actions is configured in `.github/workflows/ci.yml` to install the dependencies and run the tests on pushes and pull requests.

## Run the Full Pipeline

The helper script runs the main workflow:

```bash
bash scripts/run_all.sh
```

It downloads the dataset, processes it, trains configurations with 1, 2, and 4 local workers, evaluates the saved model, benchmarks serving replicas, and generates charts.

**Note:** This workflow can be resource-intensive. For a first run, execute the stages individually and check each output before continuing.

## Results

Generated experiment outputs are stored in `results/`:

| File | Description |
|---|---|
| `spark_metrics.json` | Raw and cleaned record counts, class balance, partitions, and processing time |
| `train_w<N>.json` | Worker count, global batch size, architecture, epoch times, and validation accuracy |
| `metrics.json` | Test accuracy, precision, recall, F1-score, and confusion matrix |
| `errors_sample.csv` | Sample of misclassified reviews |
| `serve_r<N>.json` | Replica count, requests, concurrency, latency, and throughput |
| `train_scaling.png` | Training time comparison chart |
| `serve_scaling.png` | Serving throughput comparison chart |

These files are generated when the relevant pipeline stages are run; they are not included as precomputed experiment results in the source archive.

## Notes and Limitations

- The TensorFlow launcher runs multiple worker processes on one machine. It does not demonstrate training across multiple physical machines, and speedup may be limited by local hardware.
- Ray Serve replicas run on the available Ray deployment unless a real Ray cluster is configured.
- More workers or replicas do not automatically guarantee better performance; results depend on CPU, memory, workload, and system configuration.
- The model performs binary sentiment classification. It does not identify specific emotions, topics, or movie aspects.
- The unlabeled IMDb `unsup` reviews are not used.
- Performance on reviews from domains other than IMDb may differ.

## Dataset

The project uses the IMDb Large Movie Review Dataset. Refer to the original dataset page for dataset details and terms:

https://ai.stanford.edu/~amaas/data/sentiment/

## License

No project license file is included in the source archive. Add a `LICENSE` file if you intend to distribute the project under specific reuse terms.

---

**Project:** Distributed Movie Review Sentiment Analysis Pipeline  
**Task:** Binary Sentiment Classification  
**Dataset:** IMDb Large Movie Review Dataset  
**Workflow:** PySpark → TensorFlow Distributed Training → Ray Serve → Benchmarking
