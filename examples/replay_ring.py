"""Rebuild both Ring-BP-Dynamic TML tables from authorized aligned CSVs."""

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from segmentdb.modeling import PULSE_COLUMNS
from segmentdb.ring import SOURCE, eligible_windows, feature_batches


SPLIT = Path(__file__).resolve().parents[1] / "splits" / "ring-bp-dynamic-v1.json"
SPLIT_SHA256 = "0e3a15463f7dc9e7d76d12a93f707c48e740719da94d80771afd44b4f7ae4fbd"
FEATURES = list(PULSE_COLUMNS[6:])
COLUMNS = [*PULSE_COLUMNS[:4], "batch", "original_split", "sbp", "dbp", *FEATURES]
# Reference digests come from the saved two-batch tables after replacing
# private group and window keys with the positional keys used in this replay.
EXPECTED = {
    "test": "d53272f8e286822d469d273eb7d4aa29fddf38d9a6ff03f568edcd774fb7940c",
    "paper": "c6f6fd6f6b55626dba540ab220da1de9bb57bf599d0e6f44b37577e6f591b2cc",
}


def _rules():
    rules = json.loads(SPLIT.read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()
    if digest != SPLIT_SHA256:
        raise ValueError("Unexpected Ring-BP-Dynamic split or beat choices. Restore the v1 mapping.")
    return rules


def _aligned_header(line):
    """Recognize the sample table by its columns, without relying on private filenames."""
    header = next(csv.reader([line.decode("utf-8-sig", errors="replace")]))
    return all(header.count(name) == 1 for name in SOURCE.columns)


def _recordings(source):
    """Return one binary stream opener per recording in the source's fixed order."""
    sources = []
    for folder in sorted(Path(source).iterdir(), key=lambda item: item.name):
        if not folder.is_dir():
            continue
        files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".csv"]
        if not files:
            continue
        matches = []
        for path in files:
            with path.open("rb") as stream:
                if _aligned_header(stream.readline(65536)):
                    matches.append(path)
        if len(matches) != 1:
            raise ValueError("Expected exactly one aligned CSV per recording directory")
        sources.append(partial(matches[0].open, "rb"))
    return sources


def _replay(sources, rules, scope):
    if len(sources) != rules["recordings"]:
        raise ValueError(f"Expected {rules['recordings']} aligned recording directories")
    groups = {group["position"]: group for group in rules["groups"]}
    rows = []
    for position, opener in enumerate(sources, 1):
        group = groups.get(position)
        if scope == "test" and (group is None or group["original_split"] != "test"):
            continue
        # In paper mode the other recordings must still produce no retained windows.
        expected = group["windows"] if group else []
        key = f"r{position:03d}"
        with opener() as stream:
            frame = pd.read_csv(stream, usecols=list(SOURCE.columns), dtype=float,
                                skip_blank_lines=False)
        samples = frame.loc[:, list(SOURCE.columns)].to_numpy()
        windows = list(eligible_windows(samples))
        if [w[0] for w in windows] != [w[0] for w in expected]:
            raise ValueError(f"Retained windows differ for {key}. Check input order, gaps and alignment.")
        for (window_id, ppg, sbp, dbp), (_, earlier, later) in zip(windows, expected):
            batches = feature_batches(ppg, earlier, later)
            for batch, features in zip(("earlier", "later"), batches):
                rows.append(dict(
                    dataset="ring-bp-dynamic", subject_id=key, subject_seg_id=key,
                    window_id=window_id, batch=batch, original_split=group["original_split"],
                    sbp=sbp, dbp=dbp, **features,
                ))
    return pd.DataFrame(rows, columns=COLUMNS).astype(dict.fromkeys(FEATURES, float))


def _fingerprint(frame):
    """Compare all keys and numeric values independently of Parquet encoding."""
    if list(frame) != COLUMNS:
        raise ValueError("Unexpected Ring-BP-Dynamic columns")
    digest = hashlib.sha256()
    ordered = frame.sort_values(["subject_id", "window_id", "batch"])
    for row in ordered.itertuples(index=False, name=None):
        # Unify signed zero and encode missing values explicitly.
        values = [None if pd.isna(x) else float(x) if x else 0.0 for x in row[6:]]
        line = json.dumps([*row[:6], *values], separators=(",", ":"), allow_nan=False)
        digest.update(line.encode() + b"\n")
    return digest.hexdigest()


def _validate(history, single, scope):
    if _fingerprint(history) != EXPECTED[scope]:
        raise ValueError("The historical table differs from the archive. "
                         "Check the source version, recording order and numerical libraries.")
    later = history.loc[history.batch.eq("later")].reset_index(drop=True)
    if not later.equals(single.reset_index(drop=True)):
        raise ValueError("The deduplicated table must equal the later batch")
    return {
        "groups": int(single.subject_id.nunique()),
        "windows": len(single),
        "historical_rows": len(history),
        "windows_without_features": int(single[FEATURES].isna().all(axis=1).sum()),
    }


def build_recordings(sources, root, scope="test"):
    """Build from ordered binary CSV openers, reading one recording at a time."""
    if scope not in EXPECTED:
        raise ValueError("Expected test or paper scope")
    output = Path(root) / f"ring-bp-dynamic-{scope}"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new --root. Output already exists at {output}")
    history = _replay(sources, _rules(), scope)
    single = history.loc[history.batch.eq("later")].reset_index(drop=True)
    counts = _validate(history, single, scope)

    suffix = "test" if scope == "test" else "external"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Only move the complete pair into place after verifying the saved tables.
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "tables"
        stage.mkdir()
        hashes = {}
        saved = []
        for name, table in (("historical", history), ("deduplicated", single)):
            path = stage / f"{name}-{suffix}.parquet"
            table.to_parquet(path, engine="pyarrow", index=False)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            saved.append(pd.read_parquet(path, engine="pyarrow"))
        _validate(*saved, scope)
        meta = dict(
            dataset="ring-bp-dynamic", scope=scope, counts=counts, label_unit="mmHg",
            features=FEATURES, split_sha256=SPLIT_SHA256, file_sha256=hashes,
            historical_content_sha256=EXPECTED[scope],
        )
        (stage / "replay.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return counts


def build(source, root, scope="test"):
    """Use the original directory names only to order the aligned inputs."""
    return build_recordings(_recordings(source), root, scope)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Root containing the aligned 100 Hz recording folders")
    parser.add_argument("--root", type=Path, default=Path("cohorts"), help="Output parent directory")
    parser.add_argument("--scope", choices=tuple(EXPECTED), default="test",
                        help="test for the saved test split, paper for both external splits")
    args = parser.parse_args(argv)
    try:
        counts = build(args.source, args.root, args.scope)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Verified ring-bp-dynamic-{args.scope}: {counts['groups']} groups, "
          f"{counts['historical_rows']} historical rows, {counts['windows']} deduplicated rows.")


if __name__ == "__main__":
    main()
