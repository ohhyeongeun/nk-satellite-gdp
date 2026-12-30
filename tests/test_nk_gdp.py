"""Verification test suite for nk-satellite-gdp."""

from __future__ import annotations

from src.satellite_panel import generate_calibration_panel, generate_nk_provincial_panel
from src.gdp_estimator import calibrate_models, predict_north_korea_gdp, compute_gini


def test_panel_dimensions_and_positivity() -> None:
    cal = generate_calibration_panel()
    nk = generate_nk_provincial_panel()
    assert len(cal) == 10 * 14
    assert len(nk) == 10 * 14
    assert (cal["gdp_usd_bn"] > 0).all()
    assert (nk["ntl_radiance"] > 0).all()


def test_multimodal_outperforms_ntl_only_in_cv() -> None:
    cal = generate_calibration_panel()
    models = calibrate_models(cal)
    assert models["multimodal"]["cv5_rmse_log"] < models["ntl_only"]["cv5_rmse_log"]
    assert models["cv_rmse_reduction_pct"] > 30.0
    for k in ("psi_ntl", "psi_builtup", "psi_ndvi", "psi_thermal"):
        assert models["multimodal"]["params"][k]["estimate"] > 0.0


def test_nk_darkness_bias_and_shock_regimes() -> None:
    cal = generate_calibration_panel()
    nk = generate_nk_provincial_panel()
    models = calibrate_models(cal)
    _, national, prov_2025 = predict_north_korea_gdp(nk, models)

    # NTL-Only systematically underestimates North Korean GDP due to power rationing
    bias_2025 = national.loc[national["year"] == 2025, "darkness_bias_pct"].iloc[0]
    assert bias_2025 < -15.0

    # Sanctions (2016->2018) and COVID border closure (2019->2021) produce contractions
    nat_idx = national.set_index("year")["multimodal_gdp_bn"]
    assert nat_idx[2018] < nat_idx[2016]
    assert nat_idx[2021] < nat_idx[2019]
    assert nat_idx[2025] > nat_idx[2022]

    # Pyongyang is the largest single administrative economy; Gini is bounded in (0, 1)
    assert prov_2025.iloc[0]["province"] == "Pyongyang"
    gini = compute_gini(prov_2025["pred_gdp_multimodal_bn"].to_numpy())
    assert 0.15 < gini < 0.65
