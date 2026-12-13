"""Phase 1: ingest + clean aclImdb with PySpark, write Parquet per split."""
import argparse, json, os, time
from pyspark.sql import SparkSession, functions as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/aclImdb")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--partitions", type=int, default=8)
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--metrics", default="results/spark_metrics.json")
    a = ap.parse_args()

    spark = (SparkSession.builder.master(a.master).appName("imdb-prep")
             .config("spark.sql.shuffle.partitions", a.partitions).getOrCreate())
    t0 = time.time()

    paths = [os.path.join(a.raw, s, l) for s in ("train", "test") for l in ("pos", "neg")]
    df = spark.read.text([p + "/*.txt" for p in paths], wholetext=True)
    df = df.withColumn("path", F.input_file_name())
    df = (df.withColumn("split", F.regexp_extract("path", r"/(train|test)/(pos|neg)/", 1))
            .withColumn("label", (F.regexp_extract("path", r"/(train|test)/(pos|neg)/", 2) == "pos").cast("int")))

    text = F.regexp_replace("value", r"<[^>]+>", " ")           # HTML tags
    text = F.lower(text)
    text = F.regexp_replace(text, r"[^a-z0-9\s']", " ")           # punctuation
    text = F.trim(F.regexp_replace(text, r"\s+", " "))
    df = df.withColumn("text", text).select("text", "label", "split")
    raw_count = df.count()
    df = df.filter(F.length("text") > 0).dropDuplicates(["text", "split"])
    df.cache()
    clean_count = df.count()

    balance = {f"{r['split']}_{r['label']}": r["count"]
               for r in df.groupBy("split", "label").count().collect()}
    for split in ("train", "test"):
        (df.filter(F.col("split") == split).drop("split").repartition(a.partitions)
           .write.mode("overwrite").parquet(os.path.join(a.out, split)))

    elapsed = time.time() - t0
    os.makedirs(os.path.dirname(a.metrics), exist_ok=True)
    json.dump({"raw_records": raw_count, "clean_records": clean_count,
               "class_balance": balance, "partitions": a.partitions,
               "elapsed_sec": round(elapsed, 2)}, open(a.metrics, "w"), indent=2)
    print(f"Spark done: {raw_count} -> {clean_count} records in {elapsed:.1f}s")
    spark.stop()


if __name__ == "__main__":
    main()
