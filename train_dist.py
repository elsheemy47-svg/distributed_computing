
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split


def load(split_dir):
    df = pd.read_parquet(
        split_dir,
        columns=["text", "label"]
    )

    df = df.dropna(subset=["text", "label"])

    x = df["text"].astype(str).to_numpy()
    y = df["label"].astype("float32").to_numpy()

    return x, y


def get_cluster_info(tf_config):
    if not tf_config:
        return 1, True

    config = json.loads(tf_config)

    cluster = config.get("cluster", {})
    task = config.get("task", {})

    workers = len(cluster.get("worker", []))
    chiefs = len(cluster.get("chief", []))

    total_workers = workers + chiefs

    if total_workers < 1:
        raise ValueError("Invalid TF_CONFIG cluster")

    if chiefs > 0:
        is_chief = (
            task.get("type") == "chief"
            and task.get("index") == 0
        )
    else:
        is_chief = (
            task.get("type") == "worker"
            and task.get("index") == 0
        )

    return total_workers, is_chief


def make_ds(x, y, batch_size, training=False):

    ds = tf.data.Dataset.from_tensor_slices((x, y))

    if training:
        ds = ds.shuffle(
            buffer_size=len(x),
            seed=42,
            reshuffle_each_iteration=True
        )

    ds = ds.batch(
        batch_size,
        drop_remainder=training
    )

    ds = ds.prefetch(tf.data.AUTOTUNE)

    options = tf.data.Options()

    options.experimental_distribute.auto_shard_policy = (
        tf.data.experimental.AutoShardPolicy.DATA
    )

    ds = ds.with_options(options)

    return ds


def build_model(
    arch="pooling",
    max_tokens=20000,
    seq_len=250
):

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=seq_len
    )

    inputs = tf.keras.Input(
        shape=(),
        dtype=tf.string
    )

    x = vectorizer(inputs)

    x = tf.keras.layers.Embedding(
        input_dim=max_tokens,
        output_dim=64
    )(x)

    if arch == "bilstm":
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(32)
        )(x)

    else:
        x = tf.keras.layers.GlobalAveragePooling1D()(x)

    x = tf.keras.layers.Dense(
        64,
        activation="relu"
    )(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    return model, vectorizer


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=str, default=None)

    parser.add_argument("--epochs", type=int, default=3)

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Per-replica batch size"
    )

    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--arch",
        choices=["pooling", "bilstm"],
        default="pooling"
    )

    parser.add_argument("--max-tokens", type=int, default=20000)

    parser.add_argument("--seq-len", type=int, default=250)

    parser.add_argument("--learning-rate", type=float, default=0.001)

    parser.add_argument("--model-out", type=str, default=None)

    parser.add_argument("--results-dir", type=str, default=None)

    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    if not 0 < args.validation_fraction < 1:
        raise ValueError(
            "--validation-fraction must be between 0 and 1"
        )

    tf.keras.utils.set_random_seed(42)

    project_dir = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    data_root = args.data or os.path.join(
        project_dir,
        "data",
        "processed"
    )

    train_dir = os.path.join(data_root, "train")

    model_path = args.model_out or os.path.join(
        project_dir,
        "models",
        "sentiment.keras"
    )

    results_dir = args.results_dir or os.path.join(
        project_dir,
        "results"
    )

    model_dir = os.path.dirname(model_path)

    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    os.makedirs(results_dir, exist_ok=True)

    # Load data

    x, y = load(train_dir)

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=args.validation_fraction,
        random_state=42,
        stratify=y
    )

    # Create distribution strategy

    tf_config = os.environ.get("TF_CONFIG")

    if tf_config:
        strategy = tf.distribute.MultiWorkerMirroredStrategy()
    else:
        strategy = tf.distribute.get_strategy()

    num_workers, is_chief = get_cluster_info(tf_config)

    num_replicas = strategy.num_replicas_in_sync

    global_batch = args.batch_size * num_replicas

    # Create datasets

    train_ds = make_ds(
        x_train,
        y_train,
        global_batch,
        training=True
    )

    val_ds = make_ds(
        x_val,
        y_val,
        global_batch,
        training=False
    )

    # Build model

    with strategy.scope():

        model, vectorizer = build_model(
            args.arch,
            args.max_tokens,
            args.seq_len
        )

        vectorizer.adapt(
            tf.data.Dataset.from_tensor_slices(
                x_train
            ).batch(256)
        )

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=args.learning_rate
            ),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

    # Epoch timer

    epoch_times = []

    class EpochTimer(tf.keras.callbacks.Callback):

        def on_epoch_begin(self, epoch, logs=None):
            self.start_time = time.time()

        def on_epoch_end(self, epoch, logs=None):
            epoch_times.append(
                time.time() - self.start_time
            )

    # Save best model

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        verbose=1
    )

    timer = EpochTimer()

    # Training

    print("\nStarting training...")

    print("Workers:", num_workers)
    print("Replicas:", num_replicas)
    print("Per-replica batch:", args.batch_size)
    print("Global batch:", global_batch)
    print("Epochs:", args.epochs)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[
            checkpoint,
            timer,
            tf.keras.callbacks.TerminateOnNaN()
        ],
        verbose=1
    )

    # Save results only on chief

    if is_chief:

        result = {
            "workers": num_workers,
            "replicas_in_sync": num_replicas,
            "per_replica_batch": args.batch_size,
            "global_batch": global_batch,
            "epochs_requested": args.epochs,
            "epochs_completed": len(epoch_times),
            "train_samples": len(x_train),
            "validation_samples": len(x_val),
            "arch": args.arch,
            "learning_rate": args.learning_rate,

            "epoch_times_sec": [
                round(float(t), 2)
                for t in epoch_times
            ],

            "mean_epoch_sec": round(
                float(np.mean(epoch_times)), 2
            ),

            "train_accuracy": [
                round(float(v), 4)
                for v in history.history["accuracy"]
            ],

            "val_accuracy": [
                round(float(v), 4)
                for v in history.history["val_accuracy"]
            ],

            "val_loss": [
                round(float(v), 4)
                for v in history.history["val_loss"]
            ]
        }

        result_path = os.path.join(
            results_dir,
            f"train_w{num_workers}.json"
        )

        with open(result_path, "w") as f:
            json.dump(result, f, indent=2)

        print("\nTraining completed.")

        print("Model saved:", model_path)

        print("Results saved:", result_path)


if __name__ == "__main__":
    main()

