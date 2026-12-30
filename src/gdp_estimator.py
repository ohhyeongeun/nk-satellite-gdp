"""Econometric estimation of North Korea's real GDP from multi-modal satellite data.

Compares:
  - Model 1 (NTL-Only): Henderson-style log(GDP) = b0 + psi_ntl * log(NTL) + eps
  - Model 2 (Multi-Modal Fusion): log(GDP) = b0 + psi_ntl*log(NTL)
                                           + psi_builtup*log(BuiltUp)
                                           + psi_ndvi*log(NDVI)
                                           + psi_thermal*log(Thermal) + eps
with HC1 heteroskedasticity-robust SEs, 5-fold cross-validation RMSE, and
out-of-sample estimation across North Korea's 10 administrative regions (2012-2025).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.satellite_panel import save_panels


def _fit_ols_hc1(x_mat: np.ndarray, y: np.ndarray, names: list[str]) -> dict[str, object]:
    n, k = x_mat.shape
    xtx_inv = np.linalg.inv(x_mat.T @ x_mat)
    beta = xtx_inv @ (x_mat.T @ y)
    resid = y - x_mat @ beta
    meat = x_mat.T @ ((resid**2)[:, None] * x_mat)
    cov_hc1 = (n / (n - k)) * (xtx_inv @ meat @ xtx_inv)
    se_hc1 = np.sqrt(np.diag(cov_hc1))
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(ss_res / (n - k)))

    params = {
        name: {
            "estimate": float(beta[i]),
            "se_hc1": float(se_hc1[i]),
            "t_stat": float(beta[i] / se_hc1[i]),
        }
        for i, name in enumerate(names)
    }
    return {
        "n_obs": int(n),
        "r2": float(r2),
        "rmse_log": rmse,
        "beta_vec": [float(v) for v in beta],
        "params": params,
    }


def _kfold_cv_rmse(x_mat: np.ndarray, y: np.ndarray, k_folds: int = 5, seed: int = 20261233) -> float:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k_folds)
    sq_errs = []
    for f in range(k_folds):
        val_idx = folds[f]
        tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != f])
        beta = np.linalg.lstsq(x_mat[tr_idx], y[tr_idx], rcond=None)[0]
        preds = x_mat[val_idx] @ beta
        sq_errs.extend((y[val_idx] - preds) ** 2)
    return float(np.sqrt(np.mean(sq_errs)))


def compute_gini(values: np.ndarray) -> float:
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    cum = np.cumsum(x)
    return float((n + 1 - 2.0 * np.sum(cum) / cum[-1]) / n)


def calibrate_models(cal_df: pd.DataFrame) -> dict[str, object]:
    """Fit NTL-Only vs. Multi-Modal Fusion models on cross-country panel."""
    y = cal_df["log_gdp"].to_numpy(dtype=float)

    x_ntl = np.column_stack([np.ones(len(cal_df)), cal_df["log_ntl"].to_numpy(dtype=float)])
    res_ntl = _fit_ols_hc1(x_ntl, y, ["intercept", "psi_ntl"])
    res_ntl["cv5_rmse_log"] = _kfold_cv_rmse(x_ntl, y)

    x_mm = np.column_stack(
        [
            np.ones(len(cal_df)),
            cal_df["log_ntl"].to_numpy(dtype=float),
            cal_df["log_builtup"].to_numpy(dtype=float),
            cal_df["log_ndvi"].to_numpy(dtype=float),
            cal_df["log_thermal"].to_numpy(dtype=float),
        ]
    )
    res_mm = _fit_ols_hc1(
        x_mm,
        y,
        ["intercept", "psi_ntl", "psi_builtup", "psi_ndvi", "psi_thermal"],
    )
    res_mm["cv5_rmse_log"] = _kfold_cv_rmse(x_mm, y)

    rmse_reduction_pct = (1.0 - res_mm["cv5_rmse_log"] / res_ntl["cv5_rmse_log"]) * 100.0
    return {
        "ntl_only": res_ntl,
        "multimodal": res_mm,
        "cv_rmse_reduction_pct": float(rmse_reduction_pct),
    }


def predict_north_korea_gdp(
    nk_df: pd.DataFrame,
    cal_models: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predict North Korean provincial and national real GDP (2012-2025)."""
    df = nk_df.copy()
    b_ntl = np.array(cal_models["ntl_only"]["beta_vec"], dtype=float)
    b_mm = np.array(cal_models["multimodal"]["beta_vec"], dtype=float)

    x_ntl = np.column_stack([np.ones(len(df)), df["log_ntl"].to_numpy(dtype=float)])
    x_mm = np.column_stack(
        [
            np.ones(len(df)),
            df["log_ntl"].to_numpy(dtype=float),
            df["log_builtup"].to_numpy(dtype=float),
            df["log_ndvi"].to_numpy(dtype=float),
            df["log_thermal"].to_numpy(dtype=float),
        ]
    )

    df["pred_gdp_ntl_bn"] = np.exp(x_ntl @ b_ntl)
    df["pred_gdp_multimodal_bn"] = np.exp(x_mm @ b_mm)
    # Darkness Bias (%): underestimation of NTL-Only relative to Multi-Modal Fusion
    df["darkness_bias_pct"] = (
        (df["pred_gdp_ntl_bn"] - df["pred_gdp_multimodal_bn"]) / df["pred_gdp_multimodal_bn"] * 100.0
    )

    national = (
        df.groupby("year", as_index=False)
        .agg(
            latent_true_gdp_bn=("latent_real_gdp_bn", "sum"),
            bok_benchmark_bn=("bok_benchmark_bn", "sum"),
            ntl_only_gdp_bn=("pred_gdp_ntl_bn", "sum"),
            multimodal_gdp_bn=("pred_gdp_multimodal_bn", "sum"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
    national["darkness_bias_pct"] = (
        (national["ntl_only_gdp_bn"] - national["multimodal_gdp_bn"]) / national["multimodal_gdp_bn"] * 100.0
    )
    national["mm_vs_bok_gap_pct"] = (
        (national["multimodal_gdp_bn"] - national["bok_benchmark_bn"]) / national["bok_benchmark_bn"] * 100.0
    )
    national["mm_growth_pct"] = national["multimodal_gdp_bn"].pct_change() * 100.0

    prov_2025 = df[df["year"] == 2025].copy().sort_values("pred_gdp_multimodal_bn", ascending=False)
    total_2025 = float(prov_2025["pred_gdp_multimodal_bn"].sum())
    prov_2025["gdp_share_pct"] = prov_2025["pred_gdp_multimodal_bn"] / total_2025 * 100.0

    return df, national, prov_2025


def run_full_nk_pipeline(results_dir: Path | str = "results") -> dict[str, object]:
    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)

    cal_df, nk_df = save_panels("data")
    cal_models = calibrate_models(cal_df)
    prov_all, national, prov_2025 = predict_north_korea_gdp(nk_df, cal_models)

    prov_all.to_csv(res / "nk_provincial_predictions.csv", index=False)
    national.to_csv(res / "nk_national_gdp_2012_2025.csv", index=False)
    prov_2025.to_csv(res / "nk_provincial_2025_summary.csv", index=False)

    # Shock decomposition
    nat_idx = national.set_index("year")["multimodal_gdp_bn"]
    sanctions_chg = float((nat_idx[2018] / nat_idx[2016] - 1.0) * 100.0)
    covid_chg = float((nat_idx[2021] / nat_idx[2019] - 1.0) * 100.0)
    rebound_chg = float((nat_idx[2025] / nat_idx[2022] - 1.0) * 100.0)

    gini_2025 = compute_gini(prov_2025["pred_gdp_multimodal_bn"].to_numpy())
    pyongyang_share_2025 = float(
        prov_2025.loc[prov_2025["province"] == "Pyongyang", "gdp_share_pct"].iloc[0]
    )

    summary = {
        "calibration": cal_models,
        "nk_2025_national": {
            "latent_true_gdp_bn": float(national.loc[national["year"] == 2025, "latent_true_gdp_bn"].iloc[0]),
            "bok_benchmark_bn": float(national.loc[national["year"] == 2025, "bok_benchmark_bn"].iloc[0]),
            "ntl_only_gdp_bn": float(national.loc[national["year"] == 2025, "ntl_only_gdp_bn"].iloc[0]),
            "multimodal_gdp_bn": float(national.loc[national["year"] == 2025, "multimodal_gdp_bn"].iloc[0]),
            "darkness_bias_pct": float(national.loc[national["year"] == 2025, "darkness_bias_pct"].iloc[0]),
            "provincial_gini": gini_2025,
            "pyongyang_share_pct": pyongyang_share_2025,
        },
        "shock_regimes_multimodal_pct": {
            "sanctions_2016_to_2018": sanctions_chg,
            "covid_border_2019_to_2021": covid_chg,
            "trade_rebound_2022_to_2025": rebound_chg,
        },
    }
    with (res / "nk_gdp_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    s = run_full_nk_pipeline()
    c = s["calibration"]
    print(f"NTL-Only   : R^2={c['ntl_only']['r2']:.4f}, 5-fold CV RMSE={c['ntl_only']['cv5_rmse_log']:.4f}")
    print(f"Multi-Modal: R^2={c['multimodal']['r2']:.4f}, 5-fold CV RMSE={c['multimodal']['cv5_rmse_log']:.4f} (-{c['cv_rmse_reduction_pct']:.1f}% error)")
    print("Multi-Modal Params:")
    for k, v in c["multimodal"]["params"].items():
        print(f"  {k:12s} = {v['estimate']:.4f} (SE={v['se_hc1']:.4f}, t={v['t_stat']:.2f})")
    n25 = s["nk_2025_national"]
    print(f"2025 NK GDP: Multi-Modal=${n25['multimodal_gdp_bn']:.2f}B | NTL-Only=${n25['ntl_only_gdp_bn']:.2f}B | BOK-Proxy=${n25['bok_benchmark_bn']:.2f}B")
    print(f"Darkness Bias (2025): {n25['darkness_bias_pct']:.2f}% | Pyongyang Share: {n25['pyongyang_share_pct']:.2f}% | Gini: {n25['provincial_gini']:.3f}")
    print("Shock Regimes (%):", s["shock_regimes_multimodal_pct"])
