"""Generate 4 publication-grade 300-DPI PNG figures for nk-satellite-gdp."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_all_figures(
    data_dir: Path | str = "data",
    results_dir: Path | str = "results",
    figs_dir: Path | str = "figs",
) -> list[Path]:
    res = Path(results_dir)
    out = Path(figs_dir)
    out.mkdir(parents=True, exist_ok=True)

    cal_df = pd.read_csv(Path(data_dir) / "calibration_panel.csv")
    nat_df = pd.read_csv(res / "nk_national_gdp_2012_2025.csv")
    prov_2025 = pd.read_csv(res / "nk_provincial_2025_summary.csv")
    with (res / "nk_gdp_summary.json").open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    generated: list[Path] = []

    # Figure 1: Cross-Country Calibration Fit (NTL-Only vs Multi-Modal)
    b_ntl = np.array(summary["calibration"]["ntl_only"]["beta_vec"])
    b_mm = np.array(summary["calibration"]["multimodal"]["beta_vec"])
    y_true = cal_df["log_gdp"].to_numpy()
    pred_ntl = np.column_stack([np.ones(len(cal_df)), cal_df["log_ntl"]]) @ b_ntl
    pred_mm = np.column_stack(
        [np.ones(len(cal_df)), cal_df["log_ntl"], cal_df["log_builtup"], cal_df["log_ndvi"], cal_df["log_thermal"]]
    ) @ b_mm

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0), dpi=300)
    lims = [y_true.min() - 0.2, y_true.max() + 0.2]
    ax1.scatter(y_true, pred_ntl, alpha=0.65, s=26, color="#d97724", edgecolors="none")
    ax1.plot(lims, lims, "k--", linewidth=1.2)
    ax1.set_title(f"NTL-Only Calibration (CV RMSE = {summary['calibration']['ntl_only']['cv5_rmse_log']:.4f})")
    ax1.set_xlabel("Observed log(Real GDP, USD Bn)")
    ax1.set_ylabel("Predicted log(Real GDP)")

    ax2.scatter(y_true, pred_mm, alpha=0.65, s=26, color="#1f77b4", edgecolors="none")
    ax2.plot(lims, lims, "k--", linewidth=1.2)
    ax2.set_title(f"Multi-Modal Fusion (CV RMSE = {summary['calibration']['multimodal']['cv5_rmse_log']:.4f})")
    ax2.set_xlabel("Observed log(Real GDP, USD Bn)")
    ax2.set_ylabel("Predicted log(Real GDP)")
    fig.tight_layout()
    p1 = out / "fig1_calibration_fit.png"
    fig.savefig(p1)
    plt.close(fig)
    generated.append(p1)

    # Figure 2: North Korea National Real GDP Trajectories (2012-2025)
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=300)
    ax.plot(nat_df["year"], nat_df["multimodal_gdp_bn"], "o-", color="#1f77b4", linewidth=2.3, label="Multi-Modal Fusion (NTL + Daytime)")
    ax.plot(nat_df["year"], nat_df["bok_benchmark_bn"], "s--", color="#2ca02c", linewidth=1.8, label="BOK-Style Official Benchmark")
    ax.plot(nat_df["year"], nat_df["ntl_only_gdp_bn"], "^:", color="#d62728", linewidth=2.0, label="NTL-Only (Darkness-Floor Biased)")
    ax.axvspan(2017, 2018.5, color="orange", alpha=0.14, label="UN Sanctions (2017-2018)")
    ax.axvspan(2020, 2022, color="gray", alpha=0.16, label="COVID Border Closure (2020-2022)")
    ax.set_title("Estimated Real Economic Scale of North Korea (2012-2025, USD Billions)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Estimated Real GDP (USD Billions)")
    ax.legend(frameon=True, loc="lower left", fontsize=8.0)
    fig.tight_layout()
    p2 = out / "fig2_nk_gdp_trajectories.png"
    fig.savefig(p2)
    plt.close(fig)
    generated.append(p2)

    # Figure 3: Geographic Map of North Korea's 10 Provinces (2025 GDP Share & Darkness Bias)
    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=300)
    sc = ax.scatter(
        prov_2025["lon"],
        prov_2025["lat"],
        c=prov_2025["darkness_bias_pct"],
        s=50 + 28 * prov_2025["gdp_share_pct"],
        cmap="RdYlBu",
        vmin=-55,
        vmax=-5,
        edgecolors="black",
        linewidths=0.8,
        alpha=0.92,
    )
    for _, row in prov_2025.iterrows():
        lbl = f"{row['province'].replace('_', ' ')} ({row['gdp_share_pct']:.1f}%)"
        ax.annotate(lbl, (row["lon"] + 0.08, row["lat"] + 0.04), fontsize=7.5)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label("NTL-Only Darkness Bias (%)")
    ax.set_title("North Korea 2025 Provincial GDP Share (Size) & Darkness Bias (Color)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(124.5, 131.0)
    ax.set_ylim(37.6, 42.3)
    fig.tight_layout()
    p3 = out / "fig3_provincial_gdp_map.png"
    fig.savefig(p3)
    plt.close(fig)
    generated.append(p3)

    # Figure 4: Provincial Darkness Bias Decomposition (2025)
    p_sorted = prov_2025.sort_values("darkness_bias_pct")
    fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=300)
    colors = ["#d62728" if v < -30 else "#ff7f0e" if v < -18 else "#1f77b4" for v in p_sorted["darkness_bias_pct"]]
    ax.barh(p_sorted["province"].str.replace("_", " "), p_sorted["darkness_bias_pct"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_title("Provincial NTL-Only Underestimation ('Darkness Bias') in 2025 (%)")
    ax.set_xlabel("NTL-Only vs. Multi-Modal Fusion Deviation (%)")
    fig.tight_layout()
    p4 = out / "fig4_darkness_bias_decomposition.png"
    fig.savefig(p4)
    plt.close(fig)
    generated.append(p4)

    return generated


if __name__ == "__main__":
    for p in make_all_figures():
        print(f"Generated {p}")
