"""Phase 3: evaluate saved model on the 25k test reviews."""
import argparse, json
import pandas as pd, tensorflow as tf
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/sentiment.keras")
ap.add_argument("--data", default="data/processed/test")
ap.add_argument("--out", default="results/metrics.json")
a = ap.parse_args()

df = pd.read_parquet(a.data)
model = tf.keras.models.load_model(a.model)
prob = model.predict(df["text"].astype(str).values, batch_size=256, verbose=0).ravel()
pred = (prob > 0.5).astype(int)
p, r, f1, _ = precision_recall_fscore_support(df["label"], pred, average="binary")
res = {"n_test": len(df), "accuracy": accuracy_score(df["label"], pred),
       "precision": p, "recall": r, "f1": f1,
       "confusion_matrix": confusion_matrix(df["label"], pred).tolist()}
json.dump(res, open(a.out, "w"), indent=2)
df.assign(prob=prob, pred=pred)[df["label"] != pred].head(50).to_csv("results/errors_sample.csv", index=False)
print(json.dumps(res, indent=2))
