"""CPU pulse-to-BP models for the VitalDB generalization experiment.

The predictor order, estimators and search spaces follow the classical
machine learning scripts. See docs/models.md for variations across scripts.
"""

import numpy as np


_KEYS = ("dataset", "subject_id", "subject_seg_id", "window_id")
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


def read_pulses(path):
    """Project just the model inputs from a Spark pulse-feature Parquet path."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.dataset as ds

    # Numeric-looking recording IDs in Hive partition names may start with zeros.
    partitions = ds.partitioning(pa.schema([("subject_seg_id", pa.string())]), flavor="hive")
    return pd.read_parquet(path, columns=list(PULSE_COLUMNS), engine="pyarrow", partitioning=partitions)


def pulse_predictors(frame):
    """Return a pandas frame with the 31 predictors, preserving its row index.

    The pulse job stores width as HR. ST is the systolic time PW minus DT.
    Missing landmarks remain missing until model-specific preprocessing.
    """
    values = frame.loc[:, list(_FEATURES)].astype(float).rename(columns=_WIDTHS)
    values = values.replace([np.inf, -np.inf, -99999.0], np.nan)
    values["ST"] = values["PW"] - values["DT"]
    return values


def split_subjects(frame, *, seed=0):
    """Return train/test masks for VitalDB training and held-out evaluation.

    Keep an explicit subject's recordings together within each dataset.
    All non-VitalDB rows go to the test set regardless of ID overlaps.
    """
    from sklearn.model_selection import train_test_split

    from .preprocessing import SOURCES

    if not frame["dataset"].isin(SOURCES).all():
        raise ValueError("Expected SegmentDB dataset names")
    subjects = frame["subject_id"].astype("string").str.strip()
    if subjects.isna().any() or subjects.eq("").any():
        raise ValueError("Every pulse requires an explicit subject_id")
    vital = frame["dataset"].eq("vitaldb")
    ids = sorted(subjects[vital].unique())
    if len(ids) < 2:
        raise ValueError("At least two VitalDB subjects are required")
    train_ids, _ = train_test_split(ids, test_size=0.33, random_state=seed)
    train = vital & subjects.isin(train_ids)
    return train, ~train


def _regressor(name, seed):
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
    from sklearn.base import clone
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler

    steps = []
    if name not in _BOOSTERS:
        steps.append(("impute", SimpleImputer(keep_empty_features=True)))
    if name == "knn":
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
            search_model.set_params(**search.best_params_)
            model.set_params(**search.best_params_)
    return model.fit(x, y)


def _subject_predict(model, x, keys, name):
    """Recreate the original per-subject test preprocessing for comparison."""
    from sklearn.base import clone

    output = np.empty(len(x))
    for indices in keys.groupby(["dataset", "subject_id"], observed=True).indices.values():
        transform = clone(model[:-1])
        if name == "knn":
            transform.set_params(impute__strategy="constant", impute__fill_value=0)
        batch = transform.fit_transform(x.iloc[indices])
        output[indices] = model[-1].predict(batch)
    return output


def fit_predict(frame, *, model="linear_regression", seed=0, tune=False,
                subject_preprocessing=False):
    """Train separate SBP and DBP estimators and return held-out prediction rows.

    Supply pandas pulse features from the quality-selected study cohort.
    By default, estimate all transformations on training data. The optional
    subject_preprocessing mode uses the entire test subject's predictors.
    """
    import pandas as pd

    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}")
    train, test = split_subjects(frame, seed=seed)
    features = pulse_predictors(frame)
    outputs = []
    for target in ("sbp", "dbp"):
        labels = frame[target].astype(float)
        valid = np.isfinite(labels) & labels.ne(-99999)
        fit = train & valid
        held_out = test & valid
        if not fit.any() or not held_out.any():
            raise ValueError(f"Expected valid {target} labels in both training and test data")
        estimator = _fit(model, features[fit], labels[fit], seed, tune)
        result = frame.loc[held_out, list(_KEYS)].copy()
        x = features[held_out]
        if subject_preprocessing and model not in _BOOSTERS:
            predictions = _subject_predict(estimator, x, result, model)
        else:
            predictions = estimator.predict(x)
        result["model"] = model
        result["target"] = target
        result["label"] = labels[held_out]
        result["prediction"] = predictions
        outputs.append(result)
    return pd.concat(outputs, ignore_index=True)
