import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import ShuffleSplit
from sklearn.metrics import r2_score, mean_squared_error

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.linewidth'] = 2
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.dpi'] = 300

FIGSIZE_OVERALL = (5.8, 4.6)
FIGSIZE_SINGLE = (5.6, 4.4)
FIGSIZE_SHAP_COMBO = (10.0, 4.8)
FIGSIZE_SHAP_BAR = (6.4, 4.4)
FIGSIZE_SPLIT_COMBINE = (6.6, 4.9)

SEED = 42
rng = np.random.default_rng(SEED)

TIMETAG = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTDIR = f"outputs_{TIMETAG}"
os.makedirs(OUTDIR, exist_ok=True)

csv_path = "I0_Data.csv"
df = pd.read_csv(csv_path)

features = ["HOMO", "LUMO", "Gap", "q+", "q-", "ESPmax", "ESPmin", "PSA"]
target = "I0"

blind_entries = ["A21", "A22"]
blind_label_str = ", ".join(blind_entries)

idx_blind = df.index[df["Entry"].isin(blind_entries)].to_numpy()
idx_model_pool = df.index[~df["Entry"].isin(blind_entries)].to_numpy()

X = df[features].values
y = df[target].values

X_pool, y_pool = X[idx_model_pool], y[idx_model_pool]
X_blind, y_blind = X[idx_blind], y[idx_blind]

print(f"Modeling samples: {len(idx_model_pool)}, Blind samples: {len(idx_blind)}")
print(f"Blind entries: {df.loc[idx_blind, 'Entry'].tolist()}")

MODEL_CONFIGS = {
    "SVR": SVR(kernel="rbf", C=10, gamma="scale"),
    "Ridge": Ridge(alpha=1.0, random_state=SEED),
    "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=6, random_state=SEED)
}
model_name = "SVR"

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", MODEL_CONFIGS[model_name])
])

cv = ShuffleSplit(n_splits=3, test_size=0.25, random_state=SEED)
oof_preds = {i: [] for i in idx_model_pool}


def plot_split_combined(y_tr_true, y_tr_pred, y_te_true, y_te_pred, y_bl_true, y_bl_pred,
                        split_id, outpath):
    plt.figure(figsize=FIGSIZE_SPLIT_COMBINE)


    plt.scatter(y_tr_true, y_tr_pred, s=34, alpha=0.85,
                edgecolors='white', linewidth=0.5, label="Train (in-sample)")

    plt.scatter(y_te_true, y_te_pred, s=42, alpha=0.9, marker='^',
                edgecolors='white', linewidth=0.6, label="Test (fold OOF)")

    plt.scatter(y_bl_true, y_bl_pred, s=54, alpha=0.95, marker='s',
                edgecolors='white', linewidth=0.7, label=f"Blind ({blind_label_str})")


    all_true = np.concatenate([y_tr_true, y_te_true, y_bl_true])
    all_pred = np.concatenate([y_tr_pred, y_te_pred, y_bl_pred])
    mn = float(np.min([all_true.min(), all_pred.min()]))
    mx = float(np.max([all_true.max(), all_pred.max()]))
    plt.plot([mn, mx], [mn, mx], 'r--', lw=1.4, label='Ideal')



    plt.xlabel("True I0", fontsize=10, fontweight='bold')
    plt.ylabel("Predicted I0", fontsize=10, fontweight='bold')
    plt.title(f"Split {split_id}: Train/Test/Blind — {model_name}", fontsize=12, fontweight='bold')
    plt.legend(fontsize=9, framealpha=0.9, loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.show()

split_id = 0
for train_idx_rel, test_idx_rel in cv.split(X_pool, y_pool):
    train_idx_abs = idx_model_pool[train_idx_rel]
    test_idx_abs = idx_model_pool[test_idx_rel]

    X_tr, y_tr = X[train_idx_abs], y[train_idx_abs]
    X_te, y_te = X[test_idx_abs], y[test_idx_abs]

    pipe.fit(X_tr, y_tr)
    y_tr_pred = pipe.predict(X_tr)
    y_te_pred = pipe.predict(X_te)
    y_bl_pred = pipe.predict(X_blind)

    def _metrics(y_true, y_pred):
        r2 = r2_score(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        return r2, mse, rmse


    r2_train, mse_train, rmse_train = _metrics(y_tr, y_tr_pred)
    r2_test, mse_test, rmse_test = _metrics(y_te, y_te_pred)

    print(f"[Split {split_id}]")
    print(f" Train — R2={r2_train:.4f}, MSE={mse_train:.4f}, RMSE={rmse_train:.4f}")
    print(f" Test  — R2={r2_test:.4f},  MSE={mse_test:.4f},  RMSE={rmse_test:.4f}\n")

    for i_abs, pred in zip(test_idx_abs, y_te_pred):
        oof_preds[i_abs].append(pred)

    train_split_df = df.iloc[train_idx_abs].copy()
    train_split_df["role"] = "Train"
    train_split_df["split"] = split_id
    train_split_df["y_true"] = y_tr
    train_split_df["y_pred"] = y_tr_pred
    train_split_df["abs_err"] = np.abs(y_tr - y_tr_pred)

    test_split_df = df.iloc[test_idx_abs].copy()
    test_split_df["role"] = "Test"
    test_split_df["split"] = split_id
    test_split_df["y_true"] = y_te
    test_split_df["y_pred"] = y_te_pred
    test_split_df["abs_err"] = np.abs(y_te - y_te_pred)

    split_df = pd.concat([train_split_df, test_split_df], axis=0)
    split_df = split_df[["Entry", "role", "split", "y_true", "y_pred", "abs_err"]]
    out_path = os.path.join(OUTDIR, f"split_{split_id}_predictions.csv")
    split_df.to_csv(out_path, index=False)

    plot_split_combined(y_tr, y_tr_pred, y_te, y_te_pred, y_blind, y_bl_pred,
                        split_id, os.path.join(OUTDIR, f"split_{split_id}_scatter.png"))

    split_id += 1

pipe.fit(X_pool, y_pool)
y_blind_pred_final = pipe.predict(X_blind)

import shap
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

cmap_deep_rb = LinearSegmentedColormap.from_list(
    "deep_bright_red_blue",
    [
        (0.00, "#0033FF"),
        (0.46, "#66A3FF"),
        (0.50, "#FFFFFF"),
        (0.54, "#FF8080"),
        (1.00, "#CC0000"),
    ],
    N=256
)

bg_k = min(10, len(X_pool))
background = shap.kmeans(X_pool, bg_k)
X_all = np.vstack([X_pool, X_blind])

try:
    explainer = shap.Explainer(pipe.named_steps["model"], X_pool)
    shap_values = explainer(X_all).values
except Exception:
    explainer = shap.KernelExplainer(pipe.predict, background)
    shap_values = explainer.shap_values(X_all, nsamples=200)

shap_importance = np.abs(shap_values).mean(axis=0)
fimp_df = (pd.DataFrame({"feature": features, "importance": shap_importance})
           .sort_values("importance", ascending=False)
           .reset_index(drop=True))
fimp_df.to_csv(os.path.join(OUTDIR, f"shap_importance_all{len(df)}.csv"), index=False, float_format="%.6f")

xticks_fixed = [0.00, 0.03, 0.06, 0.09]


def plot_shap_bar(fimp_df, annotate, outfile):
    plt.figure(figsize=FIGSIZE_SHAP_BAR)
    vals = fimp_df["importance"].values[::-1]
    labels = fimp_df["feature"].values[::-1]
    colors_bar = plt.cm.viridis(np.linspace(0.2, 0.8, len(fimp_df)))[::-1]
    bars = plt.barh(np.arange(len(fimp_df)), vals, color=colors_bar, height=0.65)
    plt.xlim(0, 0.09)
    plt.xticks(xticks_fixed, [f"{t:.2f}" for t in xticks_fixed], fontsize=9)
    plt.yticks(np.arange(len(fimp_df)), labels, fontsize=10, fontweight="bold")
    plt.xlabel("Mean |SHAP value|", fontsize=10, fontweight="bold")
    plt.title("Feature Importance (descending)", fontsize=12, fontweight="bold")
    plt.grid(True, axis="x", alpha=0.3)
    if annotate:
        total = float(fimp_df["importance"].sum())
        for b, v in zip(bars, vals):
            pct = (v / total * 100) if total > 0 else 0
            txt = f"{v:.3f} ({pct:.1f}%)"
            inner = v - 0.01
            plt.text(inner if inner > 0.015 else v + 0.002, b.get_y() + b.get_height() / 2,
                     txt, va="center", ha="left", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.show()


plot_shap_bar(fimp_df, True, os.path.join(OUTDIR, "shap_bar_with_numbers.png"))
plot_shap_bar(fimp_df, False, os.path.join(OUTDIR, "shap_bar_no_numbers.png"))

fig = plt.figure(figsize=FIGSIZE_SHAP_COMBO, constrained_layout=True)
gs = GridSpec(1, 2, width_ratios=[1, 1], figure=fig)
ax_bar = fig.add_subplot(gs[0])
ax_bsw = fig.add_subplot(gs[1])

vals = fimp_df["importance"].values[::-1]
labels = fimp_df["feature"].values[::-1]
colors_bar = plt.cm.viridis(np.linspace(0.2, 0.8, len(fimp_df)))[::-1]
ax_bar.barh(np.arange(len(fimp_df)), vals, color=colors_bar, height=0.65)
ax_bar.set_xlim(0, 0.09)
ax_bar.set_xticks(xticks_fixed)
ax_bar.set_xticklabels([f"{t:.2f}" for t in xticks_fixed], fontsize=9)
ax_bar.set_yticks(np.arange(len(fimp_df)))
ax_bar.set_yticklabels(labels, fontsize=10, fontweight="bold")
ax_bar.set_xlabel("Mean |SHAP value|", fontsize=10, fontweight="bold")
ax_bar.set_title("Feature Importance (descending)", fontsize=12, fontweight="bold")
ax_bar.grid(True, axis="x", alpha=0.3)

scaler = pipe.named_steps["scaler"]
X_all_scaled = scaler.transform(X_all)

COLOR_PERCENTILE = 90
VMAX_SCALE = 0.7
top_feats_order = fimp_df["feature"].iloc[:9].tolist()
top_idx = [features.index(f) for f in top_feats_order]
z_for_norm = np.abs(X_all_scaled[:, top_idx]).ravel()
vmax_base = np.percentile(z_for_norm, COLOR_PERCENTILE)
vmax = max(0.8, float(vmax_base) * VMAX_SCALE)
norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

GAMMA = 0.6


def signed_power(x, gamma):
    return np.sign(x) * (np.abs(x) ** gamma)


POINT_SIZE = 30
ALPHA = 0.92

top_feats_rev = top_feats_order[::-1]
for i, feat in enumerate(top_feats_rev):
    k = features.index(feat)
    xs = shap_values[:, k]
    z = X_all_scaled[:, k]
    z_enhanced = signed_power(z, GAMMA)
    yj = i + np.random.normal(0, 0.03, len(xs))
    ax_bsw.scatter(xs, yj, c=z_enhanced, cmap=cmap_deep_rb, norm=norm,
                   s=POINT_SIZE, alpha=ALPHA, edgecolors="none")

ax_bsw.set_yticks(range(len(top_feats_rev)))
ax_bsw.set_yticklabels(top_feats_rev, fontsize=10, fontweight="bold")
ax_bsw.set_xlabel("SHAP value (impact on model output)", fontsize=10, fontweight="bold")
ax_bsw.axvline(0, color="gray", lw=1, alpha=0.5)
ax_bsw.grid(True, axis="x", alpha=0.3)

from mpl_toolkits.axes_grid1.inset_locator import inset_axes as _inset_axes

cax = _inset_axes(ax_bsw, width="65%", height="9%", loc="lower center",
                  bbox_to_anchor=(0, -0.12, 1, 1), bbox_transform=ax_bsw.transAxes)
cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap_deep_rb),
                  cax=cax, orientation="horizontal")
cb.set_label("Feature value (z-score, gamma=0.6)", fontsize=9, fontweight="bold")
cb.set_ticks([-vmax, 0, vmax])
cb.set_ticklabels([f"-{vmax:.2f}", "0", f"{vmax:.2f}"])
cb.ax.tick_params(labelsize=8)

fig.suptitle(f"SHAP Analysis — {model_name}", y=1.02, fontsize=12, fontweight="bold")
plt.savefig(os.path.join(OUTDIR, f"shap_combined_{model_name}.png"), dpi=300)
plt.show()

print("\n==== Exporting Predictions and Metrics ====")

y_train_pred = pipe.predict(X_pool)

oof_pred_array = np.full(len(df), np.nan)
for i_abs, preds in oof_preds.items():
    if preds:
        oof_pred_array[i_abs] = np.mean(preds)
mask_oof_pool = ~np.isnan(oof_pred_array[idx_model_pool])

y_blind_pred = pipe.predict(X_blind)


def metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return r2, rmse, mse


r2_train, rmse_train, mse_train = metrics(y_pool, y_train_pred)
if np.any(mask_oof_pool):
    r2_oof, rmse_oof, mse_oof = metrics(y_pool[mask_oof_pool], oof_pred_array[idx_model_pool][mask_oof_pool])
else:
    r2_oof, rmse_oof, mse_oof = np.nan, np.nan, np.nan
r2_blind, rmse_blind, mse_blind = metrics(y_blind, y_blind_pred)

print(f"Train  — R2={r2_train:.3f}, RMSE={rmse_train:.3f}, MSE={mse_train:.3f}")
print(f"OOF    — R2={r2_oof:.3f}, RMSE={rmse_oof:.3f}, MSE={mse_oof:.3f}")
print(f"Blind  — R2={r2_blind:.3f}, RMSE={rmse_blind:.3f}, MSE={mse_blind:.3f}")

train_df = df.iloc[idx_model_pool].copy()
train_df["y_true"] = y_pool
train_df["y_pred"] = y_train_pred
train_df["abs_err"] = np.abs(train_df["y_true"] - train_df["y_pred"])
train_df.to_csv(os.path.join(OUTDIR, "train_predictions.csv"), index=False)

test_df = df.iloc[idx_model_pool].copy()
test_df["y_true"] = y_pool
test_df["y_pred"] = oof_pred_array[idx_model_pool]
test_df["abs_err"] = np.abs(test_df["y_true"] - test_df["y_pred"])
test_df.to_csv(os.path.join(OUTDIR, "test_oof_predictions.csv"), index=False)

blind_out_df = df.iloc[idx_blind].copy()
blind_out_df["y_true"] = y_blind
blind_out_df["y_pred"] = y_blind_pred
blind_out_df["abs_err"] = np.abs(blind_out_df["y_true"] - blind_out_df["y_pred"])
blind_out_df.to_csv(os.path.join(OUTDIR, "blind_predictions.csv"), index=False)

metrics_summary = pd.DataFrame([
    {"Dataset": "Train", "R2": r2_train, "RMSE": rmse_train, "MSE": mse_train},
    {"Dataset": "OOF (CV)", "R2": r2_oof, "RMSE": rmse_oof, "MSE": mse_oof},
    {"Dataset": f"Blind ({blind_label_str})", "R2": r2_blind, "RMSE": rmse_blind, "MSE": mse_blind},
])
metrics_summary.to_csv(os.path.join(OUTDIR, "metrics_summary.csv"), index=False, float_format="%.6f")

pd.set_option("display.precision", 4)
pd.set_option("display.max_rows", None)

print("\n==== Train Set: True vs Pred I0 ====")
_train_display = train_df[["Entry", "y_true", "y_pred", "abs_err"]].copy()
_train_display.rename(columns={"y_true": "True_I0", "y_pred": "Pred_I0", "abs_err": "|Error|"}, inplace=True)
print(_train_display.to_string(index=False))

print("\n==== Test Set (OOF/CV): True vs Pred I0 ====")
_test_display = test_df[["Entry", "y_true", "y_pred", "abs_err"]].copy()
_test_display.rename(columns={"y_true": "True_I0", "y_pred": "Pred_I0", "abs_err": "|Error|"}, inplace=True)
print(_test_display.to_string(index=False))

print(f"\n==== Blind Set ({blind_label_str}): True vs Pred I0 ====")
_blind_display = blind_out_df[["Entry", "y_true", "y_pred", "abs_err"]].copy()
_blind_display.rename(columns={"y_true": "True_I0", "y_pred": "Pred_I0", "abs_err": "|Error|"}, inplace=True)
print(_blind_display.to_string(index=False))

print("\n==== Files Exported ====")
print(f"- {os.path.join(OUTDIR, 'split_0_predictions.csv')}, split_1, split_2 ...")
print(f"- {os.path.join(OUTDIR, 'train_predictions.csv')}")
print(f"- {os.path.join(OUTDIR, 'test_oof_predictions.csv')}")
print(f"- {os.path.join(OUTDIR, 'blind_predictions.csv')}")
print(f"- {os.path.join(OUTDIR, 'metrics_summary.csv')}")
print(f"- {os.path.join(OUTDIR, f'shap_importance_all{len(df)}.csv')}")
print(f"- {os.path.join(OUTDIR, 'shap_bar_with_numbers.png')}")
print(f"- {os.path.join(OUTDIR, 'shap_bar_no_numbers.png')}")
print(f"- {os.path.join(OUTDIR, f'shap_combined_{model_name}.png')}")