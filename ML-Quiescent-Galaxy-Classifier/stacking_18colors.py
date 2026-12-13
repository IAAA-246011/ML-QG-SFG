"""COSMOS 18-colour full stacking classifier (seed 42)."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEED = 42
WEIGHTS = Path(__file__).resolve().parent / "weights"
BASE = ("rf", "xgb", "svm")
BANDS = ["mag_cfht_u", "mag_hst_f814w", "mag_uvista_y", "mag_uvista_j",
         "mag_uvista_h", "mag_uvista_ks", "mag_irac_ch1", "mag_irac_ch2"]
# Fixed Cohen's |d| subset in the order used by the released models.
COLOURS = (
    "cfht_u-hst_f814w", "cfht_u-uvista_y", "cfht_u-uvista_j",
    "cfht_u-uvista_h", "cfht_u-uvista_ks", "cfht_u-irac_ch1",
    "cfht_u-irac_ch2", "hst_f814w-uvista_y", "hst_f814w-uvista_j",
    "hst_f814w-uvista_h", "hst_f814w-uvista_ks", "hst_f814w-irac_ch1",
    "uvista_y-uvista_h", "uvista_y-uvista_ks", "uvista_j-uvista_h",
    "uvista_j-uvista_ks", "uvista_h-uvista_ks", "uvista_ks-irac_ch2",
)


def read_catalogue(path, labelled):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "z" not in df and "zfinal" in df:
        df = df.rename(columns={"zfinal": "z"})
    required = BANDS + ["z"] + (["label"] if labelled else [])
    missing = [name for name in required if name not in df]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for name in BANDS + ["z"]:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    mags = df[BANDS].to_numpy(dtype=float)
    keep = np.isfinite(mags).all(axis=1) & ~np.isin(
        mags, [-99, -99.9, -999, 99, 99.9]).any(axis=1)
    keep &= df["z"].between(0, 3).to_numpy()
    if labelled:
        df["label"] = df["label"].astype(str).str.strip()
        keep &= df["label"].isin(["QG", "SFG"]).to_numpy()
    print(f"{path}: retained {keep.sum()} of {len(df)} rows")
    if not keep.any():
        raise ValueError("No valid rows")
    df = df.loc[keep].copy()
    df["source_row"] = df.index
    return df


def colours(df):
    columns = []
    for name in COLOURS:
        a, b = name.split("-")
        columns.append((df["mag_" + a] - df["mag_" + b]).to_numpy(dtype=float))
    return np.column_stack(columns)


def check_partition(train, test):
    # Use the same identity columns on both sides of the split.
    if all({"ra", "dec"}.issubset(df) for df in (train, test)):
        def keys(df):
            coords = df[["ra", "dec"]].apply(pd.to_numeric).to_numpy()
            if not np.isfinite(coords).all():
                raise ValueError("Invalid coordinates")
            return [f"{ra:.12f}|{dec:.12f}" for ra, dec in coords]
    else:
        def keys(df):
            return pd.util.hash_pandas_object(df[BANDS + ["z"]], index=False)
    a, b = set(keys(train)), set(keys(test))
    if len(a) != len(train) or len(b) != len(test) or a.intersection(b):
        raise ValueError("Duplicate objects within or across the supplied partitions")


def meta_features(p, x):
    rf, xgb, svm = p.T
    return np.column_stack((p, rf * xgb, rf * svm, xgb * svm, x))


def fit(train):
    x = colours(train)
    y = (train["label"] == "QG").to_numpy(dtype=int)
    n_sfg, n_qg = np.bincount(y, minlength=2)
    if min(n_sfg, n_qg) < 5:
        raise ValueError("Five-fold training requires at least five objects per class")
    models = {
        "rf": RandomForestClassifier(
            n_estimators=600, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED),
        "xgb": XGBClassifier(
            n_estimators=900, learning_rate=0.03, max_depth=5, subsample=0.85,
            colsample_bytree=0.85, min_child_weight=5, reg_lambda=1.0,
            reg_alpha=0.0, gamma=0.0, objective="binary:logistic",
            eval_metric="logloss", tree_method="hist", n_jobs=-1,
            random_state=SEED, scale_pos_weight=float(n_sfg / n_qg)),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=3.0, gamma="scale", probability=True,
                        class_weight="balanced", random_state=SEED)),
        ]),
    }
    # Only the SVM fits a scaler within each training fold.
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y))
    oof = np.empty((len(y), 3))
    for j, name in enumerate(BASE):
        print(f"{name.upper()}: five-fold out-of-fold predictions and full refit", flush=True)
        model = models[name]
        oof[:, j] = cross_val_predict(
            model, x, y, cv=folds, method="predict_proba", n_jobs=1)[:, 1]
        model.fit(x, y)
    # Use all 24 meta-features in their original units.
    models["meta"] = Pipeline([
        ("scaler", "passthrough"),
        ("lr", LogisticRegression(penalty="elasticnet", C=0.5, l1_ratio=0.2,
                                  solver="saga", max_iter=12000, random_state=SEED)),
    ]).fit(meta_features(oof, x), y)
    return models


def load_models(folder):
    models = {}
    for name in (*BASE, "meta"):
        model = joblib.load(folder / f"{name}.joblib")
        estimator = model.named_steps["lr"] if name == "meta" else model
        if estimator.n_features_in_ != (24 if name == "meta" else 18) or not np.array_equal(
                estimator.classes_, [0, 1]):
            raise ValueError(f"Unexpected features or class order for {name}")
        models[name] = model
    return models


def predict(models, df, threshold, labelled):
    x = colours(df)
    scores = np.empty((len(df), 4))
    for start in range(0, len(df), 20000):
        batch = x[start:start + 20000]
        p = np.column_stack([models[k].predict_proba(batch)[:, 1] for k in BASE])
        q = models["meta"].predict_proba(meta_features(p, batch))[:, 1]
        scores[start:start + len(batch)] = np.column_stack((p, q))
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid predicted probabilities")
    out = df[[c for c in ("source_row", "id", "ra", "dec", "z") if c in df]].copy()
    out[["p_QG_RF", "p_QG_XGB", "p_QG_SVM", "p_QG_STACK"]] = scores
    out["threshold"] = threshold
    out["pred_label"] = np.where(scores[:, 3] >= threshold, "QG", "SFG")
    if labelled:
        out["true_label"] = df["label"]
        print(classification_report(out["true_label"], out["pred_label"],
                                    labels=["QG", "SFG"], digits=6, zero_division=0))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit and evaluate on a supplied split")
    train.add_argument("--train", type=Path, default=Path("train.csv"),
                       help="Training CSV (default: %(default)s)")
    train.add_argument("--test", type=Path, default=Path("test.csv"),
                       help="Test CSV (default: %(default)s)")
    train.add_argument("--save-dir", type=Path, help="New directory. Omit for in-memory evaluation only.")
    for mode in ("predict", "evaluate"):
        cmd = commands.add_parser(mode, help="Apply saved models to a CSV")
        cmd.add_argument("--input", type=Path,
                         default=Path("input.csv" if mode == "predict" else "test.csv"),
                         help="Input CSV (default: %(default)s)")
        cmd.add_argument("--weights", type=Path, default=WEIGHTS)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.command == "train":
        if args.save_dir is not None and args.save_dir.exists():
            parser.error("--save-dir must be a new directory")
        training = read_catalogue(args.train, labelled=True)
        test = read_catalogue(args.test, labelled=True)
        check_partition(training, test)
        models = fit(training)
        results = predict(models, test, 0.5, labelled=True)
        if args.save_dir is None:
            return
        args.save_dir.mkdir(parents=True, exist_ok=False)
        for name, model in models.items():
            joblib.dump(model, args.save_dir / f"{name}.joblib", compress=3)
        output = args.save_dir / "test_predictions.csv"
    else:
        if not 0 < args.threshold < 1:
            parser.error("--threshold must lie between 0 and 1")
        output = args.output
        if output.exists():
            parser.error("Output already exists. Choose a new filename.")
        labelled = args.command == "evaluate"
        df = read_catalogue(args.input, labelled)
        results = predict(load_models(args.weights), df, args.threshold, labelled)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False, mode="x", encoding="utf-8-sig")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
