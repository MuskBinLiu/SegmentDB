"""Run both public waveform examples on local Spark with temporary Parquet layers."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import SparkSession
from real_signals import load_mimic, load_vitaldb

from segmentdb.preprocessing import SOURCES
from segmentdb.warehouse import parse_args, run


def example(spark, root, dataset, recording, channels, hrv):
    # Only the two public 30-second examples are loaded on the driver.
    samples = [(recording, i, float(ppg), float(abp))
               for i, (ppg, abp) in enumerate(zip(*channels, strict=True))]
    raw, segments, features, clean = [
        (root / dataset / name).as_uri() for name in ("samples", "segments", "features", "clean")
    ]
    frame = spark.createDataFrame(samples, ["subject_seg_id", "index", *SOURCES[dataset].columns])
    frame.write.csv(raw, header=True)
    run(spark, parse_args(["segment", dataset, raw, segments]))
    options = ["--hrv"] if hrv else []
    run(spark, parse_args(["features", dataset, segments, features, "--partitions", "2", *options]))
    run(spark, parse_args(["select", dataset, features, clean]))
    fields = ["dataset", "ppg_length", "sbp_median", "dbp_median", "ppg_snr", "ppg_ypeak"]
    if hrv:
        fields.append("ppg_mean_hr")
    return spark.read.parquet(clean).select(*fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hrv", action="store_true", help="Include heart rate variability")
    args = parser.parse_args()
    spark = (SparkSession.builder.master("local[2]").appName("SegmentDB public recordings")
             .config("spark.sql.shuffle.partitions", 2).getOrCreate())
    with TemporaryDirectory() as directory:
        try:
            root = Path(directory).resolve()
            mimic = example(spark, root, "mimic-iii", "3981728_0018", load_mimic(), args.hrv)
            vital = example(spark, root, "vitaldb", "caseid_1_art_ppg", load_vitaldb(), args.hrv)
            mimic.unionByName(vital).orderBy("dataset").show(truncate=False)
        finally:
            spark.stop()


if __name__ == "__main__":
    main()
