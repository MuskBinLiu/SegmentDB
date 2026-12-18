"""Exercise historical TML evaluation with synthetic windows only."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


def _observations(dataset, rows):
    import pandas as pd

    from segmentdb.modeling import PULSE_COLUMNS

    columns = ["subject_id", "window_id", "batch", "original_split", "sbp", "dbp"]
    return pd.DataFrame(rows, columns=columns).assign(
        dataset=dataset, **dict.fromkeys(PULSE_COLUMNS[6:], np.nan)
    )


def _predictions(frame):
    import pandas as pd

    keys = frame[["dataset", "subject_id", "window_id", "batch"]]
    return pd.concat([
        keys.assign(model="knn", target=target, prediction=frame[target.lower()] + 1.)
        for target in ("SBP", "DBP")
    ], ignore_index=True)


def _paper(dataset):
    sizes = ((146, 149), (73, 77)) if dataset == "ppg-bp" else ((18, 222), (10, 174))
    rows = []
    for split, (subjects, windows) in zip(("train", "test"), sizes):
        for i in range(windows):
            window = i // subjects
            pressure = 100 if dataset == "ppg-bp" else 100 + window
            for batch in ("earlier", "later"):
                rows.append((f"{split}-{i % subjects}", window, batch, split, pressure, pressure - 30))
    return _observations(dataset, rows)


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("pandas", "pyarrow")), "requires the models extra")
class TmlEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.frame = _observations("ring-bp-dynamic", [
            ("person-a", 0, "earlier", "train", 100, 60),
            ("person-a", 0, "later", "train", 100, 60),
            ("person-a", 1, "later", "train", 110, 60),
            ("person-b", 0, "later", "test", 120, 80),
        ])
        self.predictions = _predictions(self.frame)
        self.predictions.loc[:3, "prediction"] = [98, 100, 112, 130]

    def test_alignment_population_sd_and_equal_subject_weights(self):
        from examples.evaluate_tml import evaluate

        scores = evaluate(self.frame, self.predictions.iloc[::-1], scope="subset")
        sbp = scores[scores.target.eq("SBP")].set_index("metric")
        self.assertEqual(sbp.loc["ME", ["rows", "windows", "subjects"]].tolist(), [4, 3, 2])
        self.assertAlmostEqual(sbp.value.ME, 5)
        self.assertAlmostEqual(sbp.value.MAE, (4 / 3 + 10) / 2)
        self.assertAlmostEqual(sbp.value.SDE, np.sqrt(8 / 3) / 2)
        self.assertAlmostEqual(sbp.value.RMSE, (np.sqrt(8 / 3) + 10) / 2)
        self.assertAlmostEqual(sbp.value.R, np.corrcoef([98, 100, 112], [100, 100, 110])[0, 1])
        self.assertEqual(sbp.n_subjects.R, 1)
        dbp = scores[scores.target.eq("DBP")].set_index("metric")
        self.assertTrue(np.isnan(dbp.value.R))
        self.assertEqual(dbp.n_subjects.R, 0)
        self.assertEqual(dbp.value.ME, 1)

    def test_full_predictions_cover_a_subset(self):
        from examples.evaluate_tml import evaluate

        scores = evaluate(self.frame.iloc[[1, 2]], self.predictions, scope="subset")
        self.assertEqual(scores.loc[scores.target.eq("SBP") & scores.metric.eq("ME"), "value"].item(), 1)
        self.assertTrue(scores.rows.eq(2).all())
        self.assertNotIn("match", scores)
        with self.assertRaisesRegex(ValueError, "--scope paper"):
            evaluate(self.frame, self.predictions, scope="subset", reference=scores)

    def test_archive_slots_only_score_complete_windows(self):
        from examples.evaluate_tml import evaluate

        frame = _paper("ppg-bp")
        archive = _predictions(frame).drop(columns="batch")
        archive["prediction_slot"] = np.arange(len(archive)) % 2
        archive["prediction"] += 2 * archive.prediction_slot
        scores = evaluate(frame, archive.iloc[::-1], scope="paper")
        self.assertTrue(scores.prediction_key.eq("prediction_slot").all())
        self.assertTrue(scores.loc[scores.metric.eq("SDE"), "value"].eq(1).all())
        subset = frame[frame.original_split.eq("test")]
        swapped = archive.assign(prediction_slot=1 - archive.prediction_slot)
        scores = evaluate(subset, swapped, scope="subset")
        self.assertTrue(scores.loc[scores.metric.eq("ME"), "value"].eq(2).all())
        self.assertTrue(scores.rows.eq(154).all())
        with self.assertRaisesRegex(ValueError, "both batches"):
            evaluate(subset.iloc[::2], archive, scope="subset")
        with self.assertRaisesRegex(ValueError, "labels"):
            evaluate(subset.assign(sbp=np.arange(len(subset))), archive, scope="subset")
        for pred in [archive.iloc[:-1], archive.assign(batch="later"),
                     archive.assign(prediction_slot=0), archive.assign(prediction_slot=2)]:
            with self.assertRaises(ValueError):
                evaluate(subset, pred, scope="subset")

    def test_invalid_rows_and_incomplete_predictions(self):
        import pandas as pd

        from examples.evaluate_tml import evaluate

        frame, pred = self.frame, self.predictions
        for observations, predictions in [
            (frame, pred.iloc[1:]),
            (frame, pred.iloc[:4]),
            (frame, pd.concat([pred, pred.iloc[:1]])),
            (frame, pred.assign(dataset="ppg-bp")),
            (frame, pred.assign(model="unknown")),
            (frame, pred.assign(prediction=np.inf)),
            (frame, pred.assign(target="sbp")),
            (frame, pred.assign(subject_id=" ")),
            (frame, pred.assign(batch="other")),
            (pd.concat([frame, frame.iloc[:1]]), pred),
            (frame.assign(dataset=["ppg-bp"] + ["ring-bp-dynamic"] * 3), pred),
            (frame.assign(window_id=None), pred),
            (frame.assign(original_split=["train", "train", "test", "test"]), pred),
            (frame.assign(sbp=[100, 101, 110, 120]), pred),
            (frame.assign(dbp=-99999), pred),
        ]:
            with self.assertRaises(ValueError):
                evaluate(observations, predictions, scope="subset")

    def test_both_paper_cohorts_and_reference_precision(self):
        import pandas as pd

        from examples.evaluate_tml import evaluate

        for dataset, rows, subjects in [("ppg-bp", 452, 219), ("ring-bp-dynamic", 792, 28)]:
            frame = _paper(dataset)
            pred = _predictions(frame)
            metrics = dict(ME=1.00050009, MAE=0.9994998, SDE=0., RMSE=1.)
            if dataset == "ring-bp-dynamic":
                metrics["R"] = 1.
            reference = pd.DataFrame([
                dict(dataset=dataset, model="knn", target=target, metric=name, value=value)
                for target in ("SBP", "DBP") for name, value in metrics.items()
            ])
            out = evaluate(frame, pred, scope="paper", reference=reference)
            self.assertTrue(out.rows.eq(rows).all())
            self.assertTrue(out.windows.eq(rows // 2).all())
            self.assertTrue(out.subjects.eq(subjects).all())
            self.assertEqual(out.match.count(), len(reference))
            self.assertEqual(out.loc[out.match.eq(False), "metric"].tolist(), ["MAE"] * 2)
            self.assertAlmostEqual(out.difference.iloc[0], -0.00050009)
            with self.assertRaisesRegex(ValueError, "reference"):
                evaluate(frame, pred, scope="paper", reference=reference.iloc[1:])

    def test_paper_rejects_one_batch_wrong_split_sizes_and_extra_predictions(self):
        import pandas as pd

        from examples.evaluate_tml import evaluate

        frame = _paper("ppg-bp")
        pred = _predictions(frame)
        with self.assertRaisesRegex(ValueError, "both batches"):
            evaluate(frame.iloc[::2], pred, scope="paper")
        with self.assertRaisesRegex(ValueError, "original train"):
            evaluate(frame.assign(original_split="test"), pred, scope="paper")
        extra = pred.iloc[:1].assign(window_id=12345)
        with self.assertRaisesRegex(ValueError, "exactly"):
            evaluate(frame, pd.concat([pred, extra]), scope="paper")

    def test_cli_only_emits_aggregates(self):
        from examples.evaluate_tml import main

        with TemporaryDirectory() as directory, redirect_stderr(StringIO()) as err:
            obs, pred, out = [Path(directory) / f for f in ("obs.parquet", "pred.parquet", "out.csv")]
            self.frame.assign(variant="demo").to_parquet(obs, index=False)
            self.predictions.to_parquet(pred, index=False)
            args = [str(obs), str(pred)]
            with self.assertRaises(SystemExit):
                main(args)
            args += ["--scope", "subset"]
            with redirect_stdout(StringIO()) as output:
                main(args)
            self.assertIn("1 of 11", err.getvalue())
            self.assertNotIn("person-", output.getvalue())
            self.assertNotIn("subject_id", output.getvalue())
            main([*args, "--output", str(out)])
            self.assertEqual(output.getvalue().splitlines(), out.read_text().splitlines())
            with self.assertRaises(SystemExit):
                main([*args, "--output", str(out)])
