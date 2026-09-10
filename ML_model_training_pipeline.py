# -*- coding: utf-8 -*-
"""
Reproducible ML workflow for the aqueous Sn-battery additive dataset.


from pathlib import Path
import csv
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from scipy.stats import spearmanr

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

SEED = 42
DATA = "I0_database.csv"
OUTDIR = Path("ML_outputs")
FEATURES = ["HOMO", "LUMO", "Gap", "q+", "q-", "ESPmax", "ESPmin", "PSA"]
TARGET = "I0"
TOP_K = 4


def read_csv_table(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[c]) for c in FEATURES] for r in rows], dtype=float)
    y = np.array([float(r[TARGET]) for r in rows], dtype=float)
    entries = np.array([r["Entry"] for r in rows], dtype=object)
    return rows, X, y, entries


class CorrelationSelector(BaseEstimator, TransformerMixin):
    """Select top-k features by |Pearson r| using training data only."""

    def __init__(self, k=4):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        scores = []
        for j in range(X.shape[1]):
            if np.std(X[:, j]) == 0 or np.std(y) == 0:
                value = 0.0
            else:
                value = np.corrcoef(X[:, j], y)[0, 1]
                value = 0.0 if not np.isfinite(value) else abs(float(value))
            scores.append(value)
        self.scores_ = np.asarray(scores)
        self.indices_ = np.argsort(self.scores_)[::-1][: min(self.k, X.shape[1])]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.indices_]


def get_models():
    selector = ("selector", CorrelationSelector(k=TOP_K))
    models = [
        ("Dummy", Pipeline([selector, ("model", DummyRegressor(strategy="mean"))])),
        ("Linear", Pipeline([selector, ("scaler", StandardScaler()), ("model", LinearRegression())])),
        ("Ridge", Pipeline([selector, ("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])),
        ("PLS", Pipeline([selector, ("scaler", StandardScaler()), ("model", PLSRegression(n_components=2, scale=False))])),
        ("SVR", Pipeline([selector, ("scaler", StandardScaler()),
                          ("model", SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.05))])),
        ("RF", Pipeline([selector, ("model", RandomForestRegressor(
            n_estimators=80, max_depth=3, min_samples_leaf=1,
            random_state=SEED, n_jobs=1
        ))])),
    ]
    if HAS_XGBOOST:
        models.append(("XGB", Pipeline([selector, ("model", XGBRegressor(
            objective="reg:squarederror",
            n_estimators=105,
            learning_rate=0.03,
            max_depth=2,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=SEED,
            n_jobs=1,
            verbosity=0,
        ))])))
    return models


def metric_dict(y_true, y_pred):
    return {
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    OUTDIR.mkdir(exist_ok=True)
    rows, X, y, entries = read_csv_table(DATA)

    # 1) LOOCV model comparison
    fold_rows = []
    metric_rows = []
    linear_oof = {}

    for model_name, estimator in get_models():
        pred = np.zeros(len(y), dtype=float)
        for fold, (tr, te) in enumerate(LeaveOneOut().split(X), start=1):
            fit = clone(estimator)
            fit.fit(X[tr], y[tr])
            pred[te[0]] = float(np.asarray(fit.predict(X[te])).reshape(-1)[0])
            fold_rows.append([
                fold, entries[te[0]], model_name, y[te[0]], pred[te[0]],
                abs(y[te[0]] - pred[te[0]]), (y[te[0]] - pred[te[0]]) ** 2
            ])
        m = metric_dict(y, pred)
        metric_rows.append([model_name, m["RMSE"], m["MAE"], m["R2"]])
        if model_name == "Linear":
            linear_oof = {entries[i]: pred[i] for i in range(len(entries))}

    write_csv(
        OUTDIR / "LOOCV_fold_predictions.csv",
        ["Fold", "Entry", "Model", "Experimental_I0", "Predicted_I0", "Absolute_Error", "Squared_Error"],
        fold_rows,
    )
    write_csv(
        OUTDIR / "model_comparison_metrics.csv",
        ["Model", "RMSE", "MAE", "R2"],
        metric_rows,
    )

    # 2) Figure 1c: all 8 descriptors, fixed 80:20 split
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.20, random_state=SEED)
    lr = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lr.fit(X[tr], y[tr])
    pred = lr.predict(X)

    split_rows = []
    for i in range(len(y)):
        split_rows.append([
            entries[i],
            "Train" if i in set(tr) else "Test",
            y[i], pred[i], y[i] - pred[i], abs(y[i] - pred[i])
        ])
    write_csv(
        OUTDIR / "LR_80_20_predictions.csv",
        ["Entry", "Set", "Experimental_I0", "Predicted_I0", "Residual", "Absolute_Error"],
        split_rows,
    )
    print("All-descriptor LR train:", metric_dict(y[tr], pred[tr]))
    print("All-descriptor LR test :", metric_dict(y[te], pred[te]))

    # 3) Two-descriptor model (PSA + Gap), same split
    psa_idx = FEATURES.index("PSA")
    gap_idx = FEATURES.index("Gap")
    X2 = X[:, [psa_idx, gap_idx]]
    lr2 = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lr2.fit(X2[tr], y[tr])
    pred2 = lr2.predict(X2)
    two_rows = []
    for i in range(len(y)):
        two_rows.append([
            entries[i],
            "Train" if i in set(tr) else "Test",
            y[i], pred2[i], y[i] - pred2[i], abs(y[i] - pred2[i])
        ])
    write_csv(
        OUTDIR / "LR_PSA_Gap_80_20_predictions.csv",
        ["Entry", "Set", "Experimental_I0", "Predicted_I0", "Residual", "Absolute_Error"],
        two_rows,
    )

    # 4) Spearman correlation matrix
    names = FEATURES + [TARGET]
    data = np.column_stack([X, y])
    corr = np.zeros((len(names), len(names)))
    for i in range(len(names)):
        for j in range(len(names)):
            corr[i, j] = spearmanr(data[:, i], data[:, j])[0]
    write_csv(
        OUTDIR / "Spearman_correlation_matrix.csv",
        ["Feature"] + names,
        [[names[i]] + corr[i, :].tolist() for i in range(len(names))]
    )

    # 5) Pareto front: maximize PSA, minimize Gap
    pareto_rows = []
    for i, r in enumerate(rows):
        psa_i = float(r["PSA"])
        gap_i = float(r["Gap"])
        dominated = False
        for j, s in enumerate(rows):
            if i == j:
                continue
            psa_j = float(s["PSA"])
            gap_j = float(s["Gap"])
            if (psa_j >= psa_i and gap_j <= gap_i) and (psa_j > psa_i or gap_j < gap_i):
                dominated = True
                break
        pareto_rows.append([
            r["Entry"], psa_i, gap_i, float(r["q+"]), float(r["I0"]),
            linear_oof.get(r["Entry"], np.nan),
            "Dominated" if dominated else "Pareto",
        ])
    write_csv(
        OUTDIR / "Pareto_screening.csv",
        ["Entry", "PSA", "Gap", "q+", "Experimental_I0", "LOOCV_Predicted_I0_LR", "Pareto_Status"],
        pareto_rows,
    )


if __name__ == "__main__":
    main()
