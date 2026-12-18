"""CPU pulse-to-BP models for the VitalDB generalization experiment.

The predictor order, estimators and search spaces follow the classical
machine learning scripts. See the README for training and evaluation modes.
"""

import numpy as np


# Spark distinguishes recordings within a subject. TML exports need the
# batch key to pair each prediction with the correct features for a window.
_KEYS = ("dataset", "subject_id", "subject_seg_id", "window_id")
_TML_KEYS = ("dataset", "subject_id", "window_id", "batch")
# The legacy HR columns store pulse widths. Rename them to avoid confusion with heart rate.
_WIDTHS = {
    "HR": "PW", "HR_p075": "PW75", "HR_p025": "PW25", "S_p025": "SW25", "D_p05": "DW50",
}
_FEATURES = (
    "OS_area", "ON_area", "SD_area", "SO2_area", "DO2_area", "RI",
    "ON_NO2_area", "SD_DO2_area", "AN", "AI", "mNPV", "AO_Mean", "F1",
    "A1", "STD", "MAD", "Kurt", "Skew", "Hx", "SEN", "K", "SAreaK",
    "DAreaK", "DT", "DeltaT", *_WIDTHS,
)
PULSE_COLUMNS = (*_KEYS, "sbp", "dbp", *_FEATURES)
MODELS = (
    "linear_regression", "lasso_regression", "bayesian_regression", "decision_tree",
    "random_forest", "gbdt", "adaboost", "knn", "xgboost", "lightgbm", "catboost",
)
_BOOSTERS = ("xgboost", "lightgbm", "catboost")
_BAYES = ("random_forest", "gbdt", "lightgbm", "catboost")


def read_pulses(path, *, original_split=False, tml=False):
    """Project model inputs from a Spark or TML pulse-feature Parquet path.

    Request original_split on the VitalDB input when using its recorded
    membership. TML exports identify external windows by subject and batch.
    """
    import pyarrow as pa
    import pyarrow.dataset as ds

    # Numeric-looking recording IDs in Hive partition names may start with zeros.
    partitions = ds.partitioning(pa.schema([("subject_seg_id", pa.string())]), flavor="hive")
    data = ds.dataset(path, format="parquet", partitioning=partitions)
    columns = list(PULSE_COLUMNS)
    if original_split:
        if "original_split" not in data.schema.names:
            raise ValueError("The original VitalDB split requires an original_split column")
        columns.append("original_split")
    if tml:
        columns.remove("subject_seg_id")
        if "batch" in data.schema.names:
            columns.append("batch")
    frame = data.to_table(columns=columns).to_pandas()
    if original_split and not tml and frame["subject_seg_id"].isna().all():
        # A nonpartitioned archive can omit the recording key. Arrow
        # supplies nulls for the absent Hive partition column in this case.
        frame["subject_seg_id"] = frame["subject_id"]
    return frame


def _numeric(values):
    """Treat blank fields, nonfinite values and the -99999 sentinel as missing."""
    try:
        numbers = values.astype(float)
    except ValueError:
        # Older CSV-derived columns can contain empty or whitespace-only strings.
        numbers = values.replace(r"^\s*$", np.nan, regex=True).astype(float)
    return numbers.replace([np.inf, -np.inf, -99999.0], np.nan)


def pulse_predictors(frame):
    """Return a pandas frame with the 31 predictors, preserving its row index.

    The pulse job stores width as HR. ST is the systolic time PW minus DT.
    Missing landmarks remain missing until model-specific preprocessing.
    Rows with no observed predictors are retained, including both copies
    of such windows in historical PPG-BP.
    """
    # Select only the 30 input features. Convert -99999 to NaN before
    # subtraction so a missing width or duration cannot produce a spurious ST.
    values = _numeric(frame.loc[:, list(_FEATURES)]).rename(columns=_WIDTHS)
    values["ST"] = values["PW"] - values["DT"]
    return values


def split_subjects(frame, *, seed=0, split="seeded"):
    """Return train/test masks for VitalDB training and held-out evaluation.

    Keep an explicit subject's recordings together within each dataset.
    With split="original", require a recorded train/test assignment for
    every VitalDB row. All external rows are held out, including rows
    marked train in the external cohort's own original_split.
    """
    from sklearn.model_selection import train_test_split

    from .sources import SOURCES

    if not frame["dataset"].isin(SOURCES).all():
        raise ValueError("Expected SegmentDB dataset names")
    subjects = frame["subject_id"].astype("string").str.strip()
    if subjects.isna().any() or subjects.eq("").any():
        raise ValueError("Every pulse requires an explicit subject_id")
    vital = frame["dataset"].eq("vitaldb")
    if split == "original":
        if "original_split" not in frame:
            raise ValueError("The original VitalDB split requires an original_split column")
        assigned = frame["original_split"]
        if not assigned[vital].isin(["train", "test"]).all():
            raise ValueError("Each VitalDB original_split must be train or test")
        # External cohorts can have their own "train" rows. Only VitalDB
        # training rows may contribute to the fitted model.
        train = vital & assigned.eq("train")
        test = vital & assigned.eq("test")
        if not train.any() or not test.any():
            raise ValueError("The original VitalDB split requires both train and test rows")
        if subjects[train].isin(subjects[test]).any():
            raise ValueError("A VitalDB subject_id occurs in both train and test")
        return train, ~train
    if split != "seeded":
        raise ValueError("split must be 'seeded' or 'original'")
    # Sort IDs so the seeded split is independent of Parquet row order.
    ids = sorted(subjects[vital].unique())
    if len(ids) < 2:
        raise ValueError("At least two VitalDB subjects are required")
    train_ids, _ = train_test_split(ids, test_size=0.33, random_state=seed)
    train = vital & subjects.isin(train_ids)
    return train, ~train


def _regressor(name, seed):
    """Build one regressor and import optional boosting libraries only as needed."""
    from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import BayesianRidge, Lasso, LinearRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.tree import DecisionTreeRegressor

    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=seed)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(random_state=seed, verbosity=-1)
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(random_seed=seed, verbose=False, allow_writing_files=False)
    # Fit ordinary least squares and Lasso separately. Only Lasso applies an L1 penalty.
    return {
        "linear_regression": LinearRegression(),
        "lasso_regression": Lasso(max_iter=2000),
        "bayesian_regression": BayesianRidge(),
        "decision_tree": DecisionTreeRegressor(random_state=seed),
        "random_forest": RandomForestRegressor(random_state=seed),
        "gbdt": GradientBoostingRegressor(random_state=seed),
        "adaboost": AdaBoostRegressor(random_state=seed),
        "knn": KNeighborsRegressor(),
    }[name]


def _search_stages(name):
    """Yield one search space at a time, carrying XGBoost choices forward."""
    if name == "knn":
        yield {"n_neighbors": list(range(3, 20))}
    elif name == "decision_tree":
        # Remove invalid weights above 0.5 and the deprecated "auto" alias for None.
        yield {
            "splitter": ["best", "random"], "max_depth": [1, 3, 5, 7, 9, 11, 12],
            "min_samples_leaf": list(range(1, 11)),
            "min_weight_fraction_leaf": [0.1, 0.2, 0.3, 0.4, 0.5],
            "max_features": ["log2", "sqrt", None],
            "max_leaf_nodes": [None, *range(10, 100, 10)],
        }
    elif name == "adaboost":
        yield {"learning_rate": np.arange(0.05, 0.5, 0.05).tolist()}
    elif name == "random_forest":
        yield {
            "n_estimators": np.linspace(10, 1000, 200, dtype=int).tolist(),
            "max_features": ["log2", "sqrt"],
            "max_depth": np.linspace(3, 20, 17, dtype=int).tolist(),
            "bootstrap": [True, False],
        }
    elif name == "gbdt":
        yield {
            "learning_rate": [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2],
            "min_samples_split": np.linspace(0.1, 0.5, 20).tolist(),
            "min_samples_leaf": np.linspace(0.1, 0.5, 20).tolist(),
            "max_depth": list(range(3, 11)), "max_features": ["log2", "sqrt"],
            "criterion": ["squared_error", "friedman_mse"],
            "subsample": [0.5, 0.618, 0.8, 0.85, 0.9, 0.95, 1.0],
            "n_estimators": [1000],
        }
    elif name == "xgboost":
        yield {"n_estimators": np.linspace(100, 1000, 100, dtype=int).tolist()}
        yield {"max_depth": list(range(3, 11)), "min_child_weight": list(range(1, 9))}
        yield {"gamma": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}
        yield {"subsample": [0.6, 0.7, 0.8, 0.9], "colsample_bytree": [0.6, 0.7, 0.8, 0.9]}
        yield {"reg_alpha": [0.05, 0.1, 1, 2, 3], "reg_lambda": [0.05, 0.1, 1, 2, 3]}
        yield {"learning_rate": [0.01, 0.05, 0.07, 0.1, 0.2]}
    elif name == "lightgbm":
        yield {
            "max_depth": [15, 20, 25, 30, 35],
            "learning_rate": [0.01, 0.02, 0.05, 0.1, 0.15],
            "feature_fraction": [0.6, 0.7, 0.8, 0.9, 0.95],
            "bagging_fraction": [0.6, 0.7, 0.8, 0.9, 0.95],
            "bagging_freq": [2, 4, 5, 6, 8], "lambda_l1": [0, 0.1, 0.4, 0.5, 0.6],
            "lambda_l2": [0, 10, 15, 35, 40], "cat_smooth": [1, 10, 15, 20, 35],
        }
    elif name == "catboost":
        yield {
            "depth": list(range(3, 12)), "learning_rate": [0.03, 0.06, 0.08, 0.1],
            "random_strength": list(range(1, 11)), "l2_leaf_reg": list(range(1, 11)),
            # The original candidate after 110 is 12.
            "iterations": [*range(10, 120, 10), 12, *range(130, 200, 10), *range(200, 1300, 100)],
            "rsm": [i / 10 for i in range(1, 11)],
        }


def _fit(name, x, y, seed, tune):
    """Fit the pipeline for one BP target, optionally tuning it with five-fold CV."""
    from sklearn.base import clone
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler

    # The three external boosting libraries handle missing values directly.
    # Fit imputation inside each training fold for other models. Keep even
    # fully missing columns so the feature layout stays consistent across folds.
    steps = []
    if name not in _BOOSTERS:
        steps.append(("impute", SimpleImputer(keep_empty_features=True)))
    if name == "knn":
        # Scale features so large numeric ranges do not dominate neighbor distances.
        steps.append(("scale", MinMaxScaler()))
    model = Pipeline([*steps, ("regressor", _regressor(name, seed))])
    if tune:
        search_model = clone(model)
        if name == "adaboost":
            search_model.set_params(regressor__n_estimators=1000)
        elif name == "xgboost":
            search_model.set_params(
                regressor__learning_rate=0.1, regressor__max_depth=5,
                regressor__subsample=0.8, regressor__colsample_bytree=0.8,
            )
        elif name == "catboost":
            search_model.set_params(regressor__eval_metric="MAE")
        # As in the original scripts, split training rows into five folds.
        # A subject can span folds. Tuning excludes all held-out subjects.
        for stage in _search_stages(name):
            space = {"regressor__" + key: values for key, values in stage.items()}
            scoring = "neg_mean_squared_error" if name == "knn" else "neg_mean_absolute_error"
            if name in _BAYES:
                from skopt import BayesSearchCV
                from skopt.space import Categorical

                search = BayesSearchCV(
                    search_model, {k: Categorical(v) for k, v in space.items()},
                    cv=5, scoring=scoring, refit=False, random_state=seed, error_score="raise",
                )
            else:
                search = GridSearchCV(
                    search_model, space, cv=5, scoring=scoring, refit=False, error_score="raise",
                )
            search.fit(x, y)
            # Carry the best settings into the next XGBoost stage. Copy only
            # the tuned parameters to the final model to preserve its other defaults.
            search_model.set_params(**search.best_params_)
            model.set_params(**search.best_params_)
    return model.fit(x, y)


def _subject_predict(model, x, keys, name):
    """Recreate the original per-subject test preprocessing for comparison."""
    from sklearn.base import clone

    output = np.empty(len(x))
    for indices in keys.groupby(["dataset", "subject_id"], observed=True).indices.values():
        # Legacy mode refits only the transforms on all rows of one test subject.
        # The trained regressor stays fixed. TML exports disable this mode.
        transform = clone(model[:-1])
        if name == "knn":
            transform.set_params(impute__strategy="constant", impute__fill_value=0)
        batch = transform.fit_transform(x.iloc[indices])
        output[indices] = model[-1].predict(batch)
    return output


def fit_predict(frame, *, model="linear_regression", seed=0, tune=False,
                subject_preprocessing=False, split="seeded", tml=False):
    """Train separate SBP and DBP estimators and return held-out prediction rows.

    Supply pandas pulse features from the quality-selected study cohort.
    By default, estimate all transformations on training data. The optional
    subject_preprocessing mode uses the entire test subject's predictors.
    With tml=True, use training-only transformations and return predictions
    for every external row, keyed by batch, without including reference labels.
    """
    import pandas as pd

    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}")
    train, test = split_subjects(frame, seed=seed, split=split)
    keys = _TML_KEYS if tml else _KEYS
    if tml:
        if subject_preprocessing:
            raise ValueError("TML exports require training-only preprocessing")
        # Validate the VitalDB split above, then export only external predictions.
        test = frame["dataset"].ne("vitaldb")
        if not test.any() or "batch" not in frame:
            raise ValueError("TML export requires external rows with a batch column")
        external = frame.loc[test, list(keys)]
        if not external["batch"].isin(["earlier", "later"]).all():
            raise ValueError("Each external batch must be earlier or later")
        if external["window_id"].isna().any() or external.duplicated().any():
            raise ValueError("Missing window_id or duplicate external window within a batch")
    features = pulse_predictors(frame)
    outputs = []
    # A missing SBP label still leaves the row eligible for DBP training and vice versa.
    for target in ("sbp", "dbp"):
        labels = _numeric(frame[target])
        valid = labels.notna()
        fit = train & valid
        # Predict every external row in TML mode, including windows with missing
        # features. The evaluator matches labels by window and batch.
        held_out = test if tml else test & valid
        if not fit.any() or not held_out.any():
            raise ValueError(f"Expected valid {target} labels in both training and test data")
        estimator = _fit(model, features[fit], labels[fit], seed, tune)
        result = frame.loc[held_out, list(keys)].copy()
        x = features[held_out]
        if subject_preprocessing and model not in _BOOSTERS:
            predictions = _subject_predict(estimator, x, result, model)
        else:
            predictions = estimator.predict(x)
        result["model"] = model
        result["target"] = target.upper() if tml else target
        if not tml:
            result["label"] = labels[held_out]
        result["prediction"] = np.asarray(predictions, dtype=np.float64)
        outputs.append(result)
    return pd.concat(outputs, ignore_index=True)
