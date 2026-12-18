"""Run both public waveform examples on Spark. Optionally retain the Parquet layers."""

import argparse
from contextlib import nullcontext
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
    def path(layer):
        return (root / dataset / layer).as_uri()

    def job(stage, source, destination, *options):
        run(spark, parse_args([stage, dataset, path(source), path(destination), *options]))

    frame = spark.createDataFrame(samples, ["subject_seg_id", "index", *SOURCES[dataset].columns])
    frame.write.csv(path("samples"), header=True)
    job("segment", "samples", "segments")
    job("stats", "segments", "stats", "--partitions", "2")
    job("select", "stats", "clean")
    job("pulses", "clean", "pulses")
    job("pulse-features", "pulses", "descriptors")
    keys = ["dataset", "subject_seg_id", "window_id"]
    fields = ["ppg_length", "sbp_median", "dbp_median", "ppg_snr", "ppg_ypeak"]
    result = spark.read.parquet(path("clean")).select(*keys, *fields)
    pulses = spark.read.parquet(path("descriptors")).select(*keys, "OS_area", "S_p025")
    result = result.join(pulses, keys, "left")
    fields.extend(["OS_area", "S_p025"])
    if hrv:
        job("hrv", "segments", "hrv")
        metrics = spark.read.parquet(path("hrv")).select(*keys, "ppg_mean_hr")
        result = result.join(metrics, keys, "left")
        fields.append("ppg_mean_hr")
    return result.select("dataset", *fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hrv", action="store_true", help="Include heart rate variability")
    parser.add_argument("--output", type=Path, help="Keep the two public example windows and layers")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    spark = (SparkSession.builder.master("local[2]").appName("SegmentDB public recordings")
             .config("spark.sql.shuffle.partitions", 2).getOrCreate())
    with (nullcontext(args.output) if args.output else TemporaryDirectory()) as directory:
        try:
            root = Path(directory).resolve()
            mimic = example(spark, root, "mimic-iii", "3981728_0018", load_mimic(), args.hrv)
            vital = example(spark, root, "vitaldb", "caseid_1_art_ppg", load_vitaldb(), args.hrv)
            mimic.unionByName(vital).orderBy("dataset").show(truncate=False)
        finally:
            spark.stop()


if __name__ == "__main__":
    main()
