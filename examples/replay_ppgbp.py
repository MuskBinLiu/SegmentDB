"""Generate PPG-BP feature tables offline from the published v5 data ZIP."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from segmentdb.modeling import PULSE_COLUMNS
from segmentdb.ppgbp import feature_batches, replay_windows


SOURCE = "https://doi.org/10.6084/m9.figshare.5459299.v5"
SOURCE_SHA256 = "52f6b576d9dd2769fdee5a9bb804ba74d973b49e81958c4a64ae6782f476c43e"
SPLIT = Path(__file__).resolve().parents[1] / "splits" / "ppg-bp-v5.json"
SPLIT_SHA256 = "5a8afb175c33b0211919377e400705d86e78c3c12874404513a677834a170b30"
FEATURES = list(PULSE_COLUMNS[6:])
COLUMNS = [*PULSE_COLUMNS[:4], "batch", "original_split", "sbp", "dbp", *FEATURES]
# One digest per cohort covers all keys, labels, missing values and features.
# Hashing canonical rows makes validation independent of the Parquet writer.
EXPECTED = {
    "test": "e9f93857b29bf538bc223c500673f68e848a4ddae8311e22f10f7198c5199fb1",
    "paper": "a891851818878a4e25480d6665a78635b05e8577f1cf1f85259334bc6ee2afdf",
}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _rules():
    rules = json.loads(SPLIT.read_text(encoding="utf-8"))
    if _sha256(json.dumps(rules, sort_keys=True).encode()) != SPLIT_SHA256:
        raise ValueError("Unexpected PPG-BP split or clip choices. Restore the v5 split file.")
    return rules


def _subjects(archive):
    """Read only the public record key and the two cuff pressures."""
    from openpyxl import load_workbook

    data = archive.read("Data File/PPG-BP dataset.xlsx")
    book = load_workbook(BytesIO(data), read_only=True, data_only=True)
    try:
        rows = book["cardiovascular dataset"].iter_rows(min_row=3, max_col=8, values_only=True)
        subjects = sorted((int(r[1]), float(r[6]), float(r[7])) for r in rows)
    finally:
        book.close()
    if len(subjects) != 219 or len({s[0] for s in subjects}) != 219:
        raise ValueError("Expected 219 distinct subjects in PPG-BP v5")
    return subjects


def _replay(archive, rules, scope):
    test = set(rules["test_positions"])
    seconds = set(rules["second_choice_positions"])
    rows = []
    for position, (key, sbp, dbp) in enumerate(_subjects(archive), start=1):
        split = "test" if position in test else "train"
        if scope == "test" and split != "test":
            continue
        last = rules["last_clip"][position - 1]
        clips = [
            np.asarray(archive.read(f"Data File/0_subject/{key}_{i}.txt").split(), dtype=float)
            for i in range(1, last + 1)
        ]
        # The public key is only used for reading the source ZIP. Positions are
        # linkable to the public data, so generated tables should stay local.
        group = f"p{position:03d}"
        for number, pulse in replay_windows(clips, last, position in seconds):
            for batch, features in zip(("earlier", "later"), feature_batches(pulse)):
                rows.append(dict(
                    dataset="ppg-bp", subject_id=group, subject_seg_id=group, window_id=number - 1,
                    batch=batch, original_split=split, sbp=sbp, dbp=dbp, **features,
                ))
    return pd.DataFrame(rows, columns=COLUMNS)


def _fingerprint(frame):
    """Hash the full table in a fixed order at the archived four-decimal precision."""
    if list(frame) != COLUMNS:
        raise ValueError("Unexpected PPG-BP columns")
    rows = frame.sort_values(["subject_id", "window_id", "batch"])
    digest = hashlib.sha256()
    for row in rows.itertuples(index=False, name=None):
        values = [None if pd.isna(v) else round(v * 10000) for v in row[6:]]
        digest.update(json.dumps([*row[:6], *values], separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def _validate(history, single, scope):
    if _fingerprint(history) != EXPECTED[scope]:
        raise ValueError("The historical table differs from the verified v5 replay. "
                         "Check the source, split and numerical library versions.")
    later = history.loc[history.batch.eq("later")].reset_index(drop=True)
    if not later.equals(single.reset_index(drop=True)):
        raise ValueError("The deduplicated table must equal the later batch")
    return {
        "groups": int(single.subject_id.nunique()),
        "windows": len(single),
        "historical_rows": len(history),
        "windows_without_features": int(single[FEATURES].isna().all(axis=1).sum()),
    }


def build(source, root, scope="test"):
    """Validate and write both versions in a new directory under root."""
    if scope not in EXPECTED:
        raise ValueError("Expected test or paper scope")
    output = Path(root) / f"ppg-bp-{scope}"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new --root. Output already exists at {output}")
    data = Path(source).read_bytes()
    if _sha256(data) != SOURCE_SHA256:
        raise ValueError("Expected the original PPG-BP Database.zip (file 9441097) from Figshare v5")
    with ZipFile(BytesIO(data)) as archive:
        history = _replay(archive, _rules(), scope)
    single = history.loc[history.batch.eq("later")].reset_index(drop=True)
    counts = _validate(history, single, scope)

    suffix = "test" if scope == "test" else "external"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the pair together only after both Parquet files pass a read-back check.
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "tables"
        stage.mkdir()
        hashes = {}
        saved = []
        for name, table in (("historical", history), ("deduplicated", single)):
            path = stage / f"{name}-{suffix}.parquet"
            table.to_parquet(path, engine="pyarrow", index=False)
            hashes[path.name] = _sha256(path.read_bytes())
            saved.append(pd.read_parquet(path))
        _validate(*saved, scope)
        meta = dict(
            source=SOURCE, source_sha256=SOURCE_SHA256, split_sha256=SPLIT_SHA256,
            scope=scope, counts=counts, label_unit="mmHg", features=FEATURES,
            historical_content_sha256=EXPECTED[scope], file_sha256=hashes,
        )
        (stage / "replay.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Unmodified PPG-BP Database.zip from Figshare v5")
    parser.add_argument("--root", type=Path, default=Path("cohorts"), help="Output parent directory")
    parser.add_argument("--scope", choices=tuple(EXPECTED), default="test",
                        help="test for the saved test split, paper for both external splits")
    args = parser.parse_args(argv)
    try:
        counts = build(args.archive, args.root, args.scope)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Verified ppg-bp-{args.scope}: {counts['groups']} groups, "
          f"{counts['historical_rows']} historical rows, {counts['windows']} deduplicated rows, "
          f"{counts['windows_without_features']} windows without features.")


if __name__ == "__main__":
    main()
