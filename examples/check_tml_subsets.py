"""Verify the saved TML test subsets locally without training or scoring."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from examples import evaluate_tml as tml
from segmentdb.modeling import MODELS, PULSE_COLUMNS


_HISTORICAL = "historical-test.parquet"
_DEDUPLICATED = "deduplicated-test.parquet"
_ARCHIVE = "archive-predictions.parquet"
_PAYLOADS = (_HISTORICAL, _DEDUPLICATED, _ARCHIVE, "test-scores.csv")


def _read(folder, name):
    path = folder / name
    if path.resolve() != path:
        raise ValueError(f"Expected a local file inside the test folder for {name}")
    return path.read_bytes()


def _load_tables(folder, dataset):
    """对照清单核验四个文件的摘要，读取三张 Parquet 表并核对列名与规模。"""
    manifest = json.loads(_read(folder, "manifest.json"))
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1
            or manifest.get("dataset") != dataset):
        raise ValueError("Expected a version 1 manifest for the selected dataset")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(_PAYLOADS):
        raise ValueError("Expected exactly the four test payloads in manifest.json")

    # Use fixed names and parse only the bytes that passed the digest check.
    payloads = {}
    for name in _PAYLOADS:
        data = _read(folder, name)
        digest = hashlib.sha256(data).hexdigest()
        if not isinstance(files[name], dict) or files[name].get("sha256") != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        payloads[name] = data

    tables = {}
    groups, windows = tml._PAPER[dataset]["test"]
    for name in (_HISTORICAL, _DEDUPLICATED, _ARCHIVE):
        table = pd.read_parquet(BytesIO(payloads[name]))
        columns = ({*tml._PREDICTIONS, "prediction_slot"} if name == _ARCHIVE
                   else {*PULSE_COLUMNS, "batch", "original_split"})
        if not table.columns.is_unique or set(table.columns) != columns:
            raise ValueError(f"Unexpected columns in {name}")
        info = files[name]
        counts = info.get("rows"), info.get("records"), info.get("windows")
        if counts != (len(table), groups, windows):
            raise ValueError(f"Unexpected manifest counts for {name}")
        tables[name] = table
    return tables


def _check_archive(predictions, later, dataset):
    """以 later 的唯一窗口为基准，检查每个模型、每个血压目标是否都有两条归档预测。"""
    tml._check_keys(predictions, dataset, "prediction_slot", ("model", "target"))
    tml._check_numbers(predictions, ["prediction"])
    # 上面已排除重复键。再核对总行数和各列的取值范围，就能发现缺失组合。
    expected = len(later) * len(MODELS) * len(tml._TARGETS) * 2
    windows = pd.MultiIndex.from_frame(later[tml._WINDOW])
    keys = pd.MultiIndex.from_frame(predictions[tml._WINDOW])
    if (len(predictions) != expected or not keys.isin(windows).all()
            or not predictions["model"].isin(MODELS).all()
            or not predictions["target"].isin(tml._TARGETS).all()):
        raise ValueError("Expected both archive slots for every test window, model and target")


def check_subset(root, dataset):
    """Check one extracted test folder and return its aggregate counts."""
    if dataset not in tml._PAPER:
        raise ValueError("Unknown test dataset")
    tables = _load_tables(Path(root).resolve() / f"{dataset}-test", dataset)
    historical = tables[_HISTORICAL]
    # 先要求历史版的每个窗口都包含两批，再单独核对是否只保留了原始测试分区。
    actual, windows = tml._check_cohort(historical, "subset", "prediction_slot")
    groups = historical["subject_id"].nunique()
    if actual != dataset or (groups, windows) != tml._PAPER[dataset]["test"]:
        raise ValueError("Unexpected test dataset or group and window counts")
    if not historical["original_split"].eq("test").all():
        raise ValueError("Expected original_split test only")
    if not historical["subject_id"].equals(historical["subject_seg_id"]):
        raise ValueError("Expected identical record group codes")
    # 两批的脉搏特征可能不同。按窗口键排序后逐列比较，确保去重版完整保留
    # later 批次的特征、缺失值和标签，不受文件行序影响。
    later = historical.loc[historical["batch"].eq("later")]
    single = tables[_DEDUPLICATED][historical.columns]
    later = later.sort_values(tml._WINDOW, ignore_index=True)
    single = single.sort_values(tml._WINDOW, ignore_index=True)
    if not single.equals(later):
        raise ValueError("Deduplicated rows must exactly match the later batch")
    _check_archive(tables[_ARCHIVE], later, dataset)
    return groups, len(historical), windows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("cohorts"),
                        help="Directory containing the extracted test folders (default: cohorts)")
    parser.add_argument("--dataset", choices=tml._PAPER, help="Check one dataset (default: both)")
    args = parser.parse_args(argv)
    for dataset in ([args.dataset] if args.dataset else tml._PAPER):
        try:
            groups, rows, windows = check_subset(args.root, dataset)
        except (OSError, ValueError) as exc:
            parser.error(f"{dataset}: {exc}")
        print(f"{dataset}: OK, {groups} groups, {rows} historical rows, "
              f"{windows} distinct windows, {len(MODELS)} models (SBP and DBP)")


if __name__ == "__main__":
    main()
