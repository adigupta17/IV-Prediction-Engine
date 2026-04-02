"""
Implied Volatility Prediction: ML (Gradient Boosting) vs Black-Scholes Baseline
=================================================================================
Generates synthetic options chain data, trains two gradient-boosted models
(sklearn HistGradientBoostingRegressor ≈ LightGBM, and a Random Forest for
feature importance), compares out-of-sample RMSE against a Black-Scholes IV
baseline, and produces feature importance analysis.

Drop-in upgrade: if lightgbm / xgboost are installed, swap them in trivially.
"""

import numpy as np
import pandas as pd
import warnings
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import (
    HistGradientBoostingRegressor,   # histogram-based GBDT  ≈ LightGBM
    RandomForestRegressor,           # RF for feature importance comparison
)
from sklearn.inspection import permutation_importance

# Data Generation

np.random.seed(42)
N = 60_000   # options across many underlyings / dates

# Underlying & contract params
S  = np.random.uniform(50, 500, N)                  # spot price
K  = S * np.random.uniform(0.70, 1.30, N)           # strike  (±30% moneyness)
T  = np.random.uniform(7/365, 2.0, N)               # time-to-expiry [yrs]
r  = np.random.uniform(0.01, 0.06, N)               # risk-free rate
q  = np.random.uniform(0.00, 0.03, N)               # dividend yield
cp = np.random.choice([1, -1], N)                   # 1=call, -1=put

# "True" IV surface with smile/skew/term-structure
moneyness   = np.log(K / S)                         # log-moneyness
atm_vol     = 0.20 + 0.10 * np.random.randn(N)     # ATM vol per option
smile       = 0.08 * moneyness**2                   # curvature (smile)
skew        = -0.05 * moneyness                     # left-skew
term_adj    = 0.04 / np.sqrt(T)                     # short-tenor vol premium
true_iv     = np.clip(atm_vol + smile + skew + term_adj, 0.05, 1.20)

# Black-Scholes price using true IV 
def bs_price(S, K, T, r, q, sigma, cp):
    """Vectorised Black-Scholes price."""
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        price = np.where(
            cp == 1,
            S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2),
            K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1),
        )
    return np.maximum(price, 0.0)

market_price = bs_price(S, K, T, r, q, true_iv, cp)
# Add realistic bid-ask noise
market_price *= 1 + np.random.normal(0, 0.005, N)
market_price  = np.maximum(market_price, 1e-4)

# Black-Scholes IV inversion (Newton / Brent)
def bs_iv_scalar(price, S, K, T, r, q, cp_flag):
    """Return BS implied vol (scalar). Returns NaN if inversion fails."""
    intrinsic = max((cp_flag * (S - K)) * np.exp(-q * T), 0)
    if price <= intrinsic + 1e-6:
        return np.nan
    try:
        f = lambda sigma: bs_price(S, K, T, r, q, sigma, cp_flag) - price
        return brentq(f, 1e-4, 10.0, xtol=1e-6, maxiter=200)
    except Exception:
        return np.nan

print(f"Computing Black-Scholes IV for {N:,} options …")
bs_iv = np.array([
    bs_iv_scalar(market_price[i], S[i], K[i], T[i], r[i], q[i], cp[i])
    for i in range(N)
])

# Features

df = pd.DataFrame({
    "S": S, "K": K, "T": T, "r": r, "q": q,
    "cp": cp,
    "market_price": market_price,
    "bs_iv": bs_iv,
    "true_iv": true_iv,
})

df["log_moneyness"]   = np.log(df["K"].values / df["S"].values)
df["forward_price"]   = df["S"].values * np.exp((df["r"].values - df["q"].values) * df["T"].values)
df["forward_moneyness"] = np.log(df["forward_price"].values / df["K"].values)
df["sqrt_T"]          = np.sqrt(df["T"].values)
df["1_over_sqrtT"]    = 1.0 / df["sqrt_T"].values
df["intrinsic"]       = np.maximum(df["cp"].values * (df["S"].values - df["K"].values), 0)
df["time_value"]      = df["market_price"].values - df["intrinsic"].values
df["price_to_S"]      = df["market_price"].values / df["S"].values
df["moneyness_sq"]    = df["log_moneyness"].values**2
df["T_sq"]            = df["T"].values**2
df["moneyness_x_T"]   = df["log_moneyness"].values * df["T"].values
df["is_call"]         = (df["cp"].values == 1).astype(int)

# Drop rows where BS IV inversion failed
df.dropna(subset=["bs_iv", "true_iv"], inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"Clean dataset: {len(df):,} rows")

FEATURES = [
    "log_moneyness", "forward_moneyness", "T", "sqrt_T", "1_over_sqrtT",
    "r", "q", "price_to_S", "intrinsic", "time_value",
    "moneyness_sq", "T_sq", "moneyness_x_T", "is_call",
]
TARGET = "true_iv"

X = df[FEATURES].values
y = df[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Baseline black scholes IV

_, idx_test = train_test_split(np.arange(len(df)), test_size=0.20, random_state=42)
bs_pred_test = df["bs_iv"].values[idx_test]
y_test_ref   = df[TARGET].values[idx_test]

# Mask valid BS predictions
mask = ~np.isnan(bs_pred_test)
rmse_bs = np.sqrt(mean_squared_error(y_test_ref[mask], bs_pred_test[mask]))
print(f"\nBlack-Scholes baseline RMSE : {rmse_bs:.6f}")

# HIST GRADIENT BOOSTING  (sklearn ≈ LightGBM)
results   = {}
feat_imps = {}

print("\nTraining HistGradientBoosting (≈ LightGBM) …")
hgb = HistGradientBoostingRegressor(
    max_iter=500,
    learning_rate=0.05,
    max_leaf_nodes=63,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=True,
    n_iter_no_change=30,
    validation_fraction=0.1,
    random_state=42,
    verbose=0,
)
hgb.fit(X_train, y_train)
hgb_pred = hgb.predict(X_test)
rmse_hgb = np.sqrt(mean_squared_error(y_test, hgb_pred))
print(f"HistGBT RMSE               : {rmse_hgb:.6f}")
results["HistGBT (≈LGB)"] = (hgb_pred, rmse_hgb)
# Permutation importance on a 5k subsample (fast)
perm_idx = np.random.choice(len(X_test), 5000, replace=False)
pi = permutation_importance(hgb, X_test[perm_idx], y_test[perm_idx],
                            n_repeats=5, random_state=42, n_jobs=-1)
feat_imps["HistGBT (≈LGB)"] = pi.importances_mean.clip(0)

# RANDOM FOREST  (second ML model — faster, tree-based, native feat-imp)
print("\nTraining Random Forest …")
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=14,
    min_samples_leaf=10,
    max_features=0.7,
    n_jobs=-1,
    random_state=42,
)
rf.fit(X_train, y_train)
rf_pred  = rf.predict(X_test)
rmse_rf  = np.sqrt(mean_squared_error(y_test, rf_pred))
print(f"Random Forest RMSE         : {rmse_rf:.6f}")
results["Random Forest"]   = (rf_pred, rmse_rf)
feat_imps["Random Forest"] = rf.feature_importances_

# Summary

print("\n" + "=" * 52)
print(f"{'Model':<20} {'RMSE':>10}   {'vs BS':>10}")
print("-" * 52)
print(f"{'Black-Scholes (base)':<20} {rmse_bs:>10.6f}   {'—':>10}")
for name, (_, rmse) in results.items():
    improvement = (rmse_bs - rmse) / rmse_bs * 100
    print(f"{name:<20} {rmse:>10.6f}   {improvement:>9.1f}%")
print("=" * 52)

# Plotting

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.linewidth":   0.6,
    "font.family":      "monospace",
})

PALETTE = {"HistGBT (≈LGB)": "#58a6ff", "Random Forest": "#3fb950", "Black-Scholes": "#f0883e"}

fig = plt.figure(figsize=(18, 14), facecolor="#0d1117")
fig.suptitle("Implied Volatility Prediction  ·  ML vs Black-Scholes",
             fontsize=16, fontweight="bold", color="#e6edf3", y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

# (A) RMSE bar chart 
ax_rmse = fig.add_subplot(gs[0, 0])
model_names = ["Black-Scholes"] + list(results.keys())
rmse_vals   = [rmse_bs] + [v[1] for v in results.values()]
colors      = [PALETTE.get(n, "#8b949e") for n in model_names]
bars = ax_rmse.bar(model_names, rmse_vals, color=colors, width=0.5, zorder=3)
ax_rmse.bar_label(bars, fmt="%.5f", color="#c9d1d9", fontsize=8, padding=3)
ax_rmse.set_title("Out-of-Sample RMSE", fontsize=10, color="#e6edf3")
ax_rmse.set_ylabel("RMSE (IV)", fontsize=9)
ax_rmse.grid(axis="y", zorder=0)
ax_rmse.set_ylim(0, max(rmse_vals) * 1.35)
for spine in ax_rmse.spines.values():
    spine.set_visible(False)

# (B) % improvement bar chart
ax_imp = fig.add_subplot(gs[0, 1])
ml_names = list(results.keys())
imp_vals = [(rmse_bs - results[n][1]) / rmse_bs * 100 for n in ml_names]
imp_colors = [PALETTE.get(n, "#58a6ff") for n in ml_names]
bars2 = ax_imp.bar(ml_names, imp_vals, color=imp_colors, width=0.4, zorder=3)
ax_imp.bar_label(bars2, fmt="%.1f%%", color="#c9d1d9", fontsize=9, padding=3)
ax_imp.set_title("RMSE Improvement vs BS Baseline", fontsize=10, color="#e6edf3")
ax_imp.set_ylabel("% Reduction in RMSE", fontsize=9)
ax_imp.grid(axis="y", zorder=0)
ax_imp.set_ylim(0, max(imp_vals) * 1.4 if imp_vals else 1)
for spine in ax_imp.spines.values():
    spine.set_visible(False)

# (C) Predicted vs True (best model) 
ax_pv = fig.add_subplot(gs[0, 2])
best_name = min(results, key=lambda n: results[n][1])
best_pred = results[best_name][0]
sample    = np.random.choice(len(y_test), size=3000, replace=False)
ax_pv.scatter(y_test[sample], best_pred[sample],
              c=PALETTE[best_name], alpha=0.25, s=5, rasterized=True)
lo, hi = y_test.min(), y_test.max()
ax_pv.plot([lo, hi], [lo, hi], "--", color="#f85149", lw=1.5, label="Perfect")
ax_pv.set_xlabel("True IV", fontsize=9)
ax_pv.set_ylabel("Predicted IV", fontsize=9)
ax_pv.set_title(f"{best_name}: Predicted vs True IV", fontsize=10, color="#e6edf3")
ax_pv.legend(fontsize=8)
ax_pv.grid(zorder=0)
for spine in ax_pv.spines.values():
    spine.set_visible(False)

# (D) Residual distributions 
ax_res = fig.add_subplot(gs[1, :2])
bs_resid = bs_pred_test[mask] - y_test_ref[mask]
ax_res.hist(bs_resid, bins=100, color=PALETTE["Black-Scholes"],
            alpha=0.6, label="Black-Scholes", density=True)
for name, (pred, _) in results.items():
    resid = pred - y_test
    ax_res.hist(resid, bins=100, color=PALETTE[name],
                alpha=0.6, label=name, density=True)
ax_res.axvline(0, color="white", lw=1, ls="--")
ax_res.set_xlabel("Residual (Predicted – True IV)", fontsize=9)
ax_res.set_ylabel("Density", fontsize=9)
ax_res.set_title("Residual Distributions", fontsize=10, color="#e6edf3")
ax_res.legend(fontsize=9)
ax_res.grid(zorder=0)
for spine in ax_res.spines.values():
    spine.set_visible(False)

# (E) Error by moneyness bucket
ax_mon = fig.add_subplot(gs[1, 2])
log_m_test = df["log_moneyness"].values[idx_test]
bins       = np.linspace(-0.30, 0.30, 13)
bucket     = np.digitize(log_m_test, bins)
bucket_centers = 0.5 * (bins[:-1] + bins[1:])

def rmse_by_bucket(pred, true, bkt):
    rmses = []
    for b in range(1, len(bins)):
        mask_b = bkt == b
        if mask_b.sum() < 5:
            rmses.append(np.nan)
        else:
            rmses.append(np.sqrt(mean_squared_error(true[mask_b], pred[mask_b])))
    return np.array(rmses)

# BS by bucket
bs_bkt_rmse = np.array([
    np.sqrt(mean_squared_error(
        y_test_ref[mask & (bucket == b)],
        bs_pred_test[mask & (bucket == b)]
    )) if (mask & (bucket == b)).sum() > 5 else np.nan
    for b in range(1, len(bins))
])
ax_mon.plot(bucket_centers, bs_bkt_rmse, "o--",
            color=PALETTE["Black-Scholes"], label="Black-Scholes", ms=5)
for name, (pred, _) in results.items():
    bkt_rmse = rmse_by_bucket(pred, y_test, bucket)
    ax_mon.plot(bucket_centers, bkt_rmse, "o-",
                color=PALETTE[name], label=name, ms=5)
ax_mon.set_xlabel("Log-Moneyness  log(K/S)", fontsize=9)
ax_mon.set_ylabel("RMSE", fontsize=9)
ax_mon.set_title("RMSE by Moneyness Bucket", fontsize=10, color="#e6edf3")
ax_mon.legend(fontsize=8)
ax_mon.grid(zorder=0)
for spine in ax_mon.spines.values():
    spine.set_visible(False)

# (F) Feature importances 
n_fi = len(feat_imps)
for idx_fi, (name, imp) in enumerate(feat_imps.items()):
    ax_fi = fig.add_subplot(gs[2, idx_fi])
    order = np.argsort(imp)[::-1]
    top   = order[:12]
    feat_labels = [FEATURES[i] for i in top]
    feat_vals   = imp[top] / imp[top].max() * 100
    bars_fi = ax_fi.barh(feat_labels[::-1], feat_vals[::-1],
                         color=PALETTE[name], alpha=0.85)
    ax_fi.set_title(f"{name}: Feature Importance (Gain)", fontsize=10, color="#e6edf3")
    ax_fi.set_xlabel("Normalised Gain (%)", fontsize=9)
    ax_fi.grid(axis="x", zorder=0)
    for spine in ax_fi.spines.values():
        spine.set_visible(False)

# If only one model, fill last panel with error-by-T plot
if n_fi == 1:
    ax_t = fig.add_subplot(gs[2, 1])
    T_test  = df["T"].values[idx_test]
    t_bins  = np.linspace(0, 2.0, 13)
    t_bkt   = np.digitize(T_test, t_bins)
    t_centers = 0.5 * (t_bins[:-1] + t_bins[1:])
    bs_t_rmse = np.array([
        np.sqrt(mean_squared_error(
            y_test_ref[mask & (t_bkt == b)],
            bs_pred_test[mask & (t_bkt == b)]
        )) if (mask & (t_bkt == b)).sum() > 5 else np.nan
        for b in range(1, len(t_bins))
    ])
    ax_t.plot(t_centers, bs_t_rmse, "o--",
              color=PALETTE["Black-Scholes"], label="Black-Scholes", ms=5)
    for name, (pred, _) in results.items():
        t_ml_rmse = rmse_by_bucket(pred, y_test, t_bkt)
        ax_t.plot(t_centers, t_ml_rmse, "o-", color=PALETTE[name], label=name, ms=5)
    ax_t.set_xlabel("Time-to-Expiry T (years)", fontsize=9)
    ax_t.set_ylabel("RMSE", fontsize=9)
    ax_t.set_title("RMSE by Time-to-Expiry", fontsize=10, color="#e6edf3")
    ax_t.legend(fontsize=8)
    ax_t.grid(zorder=0)
    for spine in ax_t.spines.values():
        spine.set_visible(False)

plt.savefig("iv_prediction_results.png",
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
print("\nPlot saved → iv_prediction_results.png")
plt.close()

# Detailed summary table

print("\n── Detailed Metrics ──────────────────────────────────────────")
for name, (pred, rmse) in results.items():
    resid = pred - y_test
    mae   = np.mean(np.abs(resid))
    mape  = np.mean(np.abs(resid / y_test)) * 100
    r2    = 1 - np.sum(resid**2) / np.sum((y_test - y_test.mean())**2)
    print(f"{name}:")
    print(f"  RMSE  = {rmse:.6f}")
    print(f"  MAE   = {mae:.6f}")
    print(f"  MAPE  = {mape:.2f}%")
    print(f"  R²    = {r2:.6f}")

bs_resid_full = bs_pred_test[mask] - y_test_ref[mask]
bs_mae  = np.mean(np.abs(bs_resid_full))
bs_mape = np.mean(np.abs(bs_resid_full / y_test_ref[mask])) * 100
bs_r2   = 1 - np.sum(bs_resid_full**2) / np.sum(
              (y_test_ref[mask] - y_test_ref[mask].mean())**2)
print(f"Black-Scholes baseline:")
print(f"  RMSE  = {rmse_bs:.6f}")
print(f"  MAE   = {bs_mae:.6f}")
print(f"  MAPE  = {bs_mape:.2f}%")
print(f"  R²    = {bs_r2:.6f}")
print("─" * 60)
