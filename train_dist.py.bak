"""Phase 2: distributed training with MultiWorkerMirroredStrategy.
Single process: runs without TF_CONFIG. Multi-worker: see scripts/launch_local_workers.sh"""
import argparse, json, os, tempfile, time
import numpy as np, pandas as pd, tensorflow as tf


def load(split_dir):
    df = pd.read_parquet(split_dir)
    return df["text"].astype(str).values, df["label"].astype("float32").values


def make_ds(x, y, batch, shuffle):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(10000, seed=42)
    opts = tf.data.Options()
    opts.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA
    return ds.batch(batch).with_options(opts).prefetch(tf.data.AUTOTUNE)


def build_model(vocab, max_tokens, seq_len, arch):
    inp = tf.keras.Input(shape=(), dtype=tf.string)
    x = tf.keras.layers.TextVectorization(max_tokens=max_tokens, output_sequence_length=seq_len,
                                          vocabulary=vocab)(inp)
    x = tf.keras.layers.Embedding(max_tokens, 64, mask_zero=(arch == "bilstm"))(x)
    if arch == "bilstm":
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32))(x)
    else:
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    m = tf.keras.Model(inp, out)
    m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return m


class EpochTimer(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None): self.times = []
    def on_epoch_begin(self, e, logs=None): self.t = time.time()
    def on_epoch_end(self, e, logs=None): self.times.append(time.time() - self.t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--model-out", default="models/sentiment.keras")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-per-worker", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--arch", choices=["bilstm", "pooling"], default="pooling")
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(42)

    tf_config = json.loads(os.environ.get("TF_CONFIG", "{}"))
    n_workers = len(tf_config.get("cluster", {}).get("worker", [1]))
    idx = tf_config.get("task", {}).get("index", 0)
    is_chief = idx == 0
    strategy = (tf.distribute.MultiWorkerMirroredStrategy() if tf_config
                else tf.distribute.get_strategy())

    x, y = load(os.path.join(a.data, "train"))
    xt, yt = load(os.path.join(a.data, "test"))
    # vocabulary is adapted outside the strategy scope, on train only
    vec = tf.keras.layers.TextVectorization(max_tokens=a.max_tokens, output_sequence_length=a.seq_len)
    vec.adapt(x)
    vocab = vec.get_vocabulary()

    global_batch = a.batch_per_worker * n_workers
    train_ds = make_ds(x, y, global_batch, True)
    val_ds = make_ds(xt, yt, global_batch, False)
    with strategy.scope():
        model = build_model(vocab, a.max_tokens, a.seq_len, a.arch)

    timer = EpochTimer()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=a.epochs, verbose=2 if is_chief else 0,
                     callbacks=[timer, tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])

    save_path = a.model_out if is_chief else os.path.join(tempfile.mkdtemp(), "m.keras")
    os.makedirs(os.path.dirname(a.model_out) or ".", exist_ok=True)
    model.save(save_path)

    if is_chief:
        os.makedirs(a.results_dir, exist_ok=True)
        json.dump({"workers": n_workers, "global_batch": global_batch, "arch": a.arch,
                   "epoch_times_sec": [round(t, 2) for t in timer.times],
                   "mean_epoch_sec": round(float(np.mean(timer.times)), 2),
                   "val_accuracy": [round(v, 4) for v in hist.history["val_accuracy"]]},
                  open(os.path.join(a.results_dir, f"train_w{n_workers}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
