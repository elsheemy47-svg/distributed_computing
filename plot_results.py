"""Phase 6: charts from results/*.json."""
import glob, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

tr = sorted((json.load(open(f)) for f in glob.glob("results/train_w*.json")), key=lambda d: d["workers"])
if tr:
    plt.figure(); plt.plot([d["workers"] for d in tr], [d["mean_epoch_sec"] for d in tr], "o-")
    plt.xlabel("workers"); plt.ylabel("mean epoch time (s)"); plt.title("Training time vs workers")
    plt.savefig("results/train_scaling.png", dpi=150)
sv = sorted((json.load(open(f)) for f in glob.glob("results/serve_r*.json")), key=lambda d: d["replicas"])
if sv:
    plt.figure(); plt.plot([d["replicas"] for d in sv], [d["throughput_rps"] for d in sv], "o-")
    plt.xlabel("replicas"); plt.ylabel("requests/sec"); plt.title("Throughput vs replicas")
    plt.savefig("results/serve_scaling.png", dpi=150)
