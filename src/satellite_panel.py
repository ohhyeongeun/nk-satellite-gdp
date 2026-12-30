"""Multi-modal satellite remote-sensing panels (2012-2025) for cross-country
calibration and North Korean provincial GDP estimation.

Generates two transparent, reproducible benchmark panels:
  1. Cross-Country Calibration Panel (10 Asian transition/developing comparator
     economies x 14 years = 140 country-years, 2012-2025) with observed real GDP
     (Billion USD) and four satellite observables:
       - VIIRS Nighttime Lights (NTL radiance sum)
       - Daytime Built-Up / Urban & Market Footprint (BuiltUp, Sentinel-2/GHSL proxy)
       - Agricultural Crop Vegetation Index (NDVI integrated growing-season proxy)
       - Industrial Thermal & Construction Activity Index (Thermal)
  2. North Korea 10-Region Provincial Panel (Pyongyang + 9 provinces x 14 years
     = 140 province-years, 2012-2025) incorporating realistic geographic coordinates,
     power-rationing NTL attenuation ("Darkness Floor" bias), and macroeconomic
     shock regimes (2017-2018 UN sanctions, 2020-2022 COVID border closure, and
     2023-2025 partial China-Russia trade rebound).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CountrySpec:
    country: str
    gdp0_usd_bn: float
    growth_rate: float
    ntl_efficiency: float
    agri_share: float


@dataclass(frozen=True)
class NKProvinceSpec:
    province: str
    lat: float
    lon: float
    gdp0_usd_bn: float
    ntl_rationing_factor: float  # < 1.0 reflects power blackouts / darkness floor
    agri_weight: float
    industrial_weight: float


CALIBRATION_COUNTRIES: tuple[CountrySpec, ...] = (
    CountrySpec("Vietnam", 195.0, 0.062, 1.05, 0.16),
    CountrySpec("Laos", 12.0, 0.052, 0.88, 0.22),
    CountrySpec("Cambodia", 16.5, 0.058, 0.92, 0.24),
    CountrySpec("Myanmar", 58.0, 0.032, 0.72, 0.28),
    CountrySpec("Mongolia", 11.8, 0.045, 0.96, 0.14),
    CountrySpec("Uzbekistan", 62.0, 0.054, 0.94, 0.25),
    CountrySpec("Kyrgyzstan", 7.2, 0.040, 0.90, 0.18),
    CountrySpec("Tajikistan", 8.1, 0.055, 0.85, 0.23),
    CountrySpec("Bangladesh", 165.0, 0.064, 0.82, 0.15),
    CountrySpec("Nepal", 22.0, 0.044, 0.78, 0.27),
)

NK_PROVINCES: tuple[NKProvinceSpec, ...] = (
    NKProvinceSpec("Pyongyang", 39.0392, 125.7625, 7.80, 0.92, 0.05, 0.70),
    NKProvinceSpec("South_Pyongan", 39.2464, 125.8719, 4.40, 0.62, 0.24, 0.50),
    NKProvinceSpec("North_Pyongan", 39.9614, 125.1972, 3.60, 0.56, 0.26, 0.45),
    NKProvinceSpec("South_Hamgyong", 39.9183, 127.5364, 3.90, 0.54, 0.20, 0.55),
    NKProvinceSpec("North_Hamgyong", 41.7956, 129.7758, 3.20, 0.50, 0.18, 0.58),
    NKProvinceSpec("South_Hwanghae", 38.0403, 125.7147, 2.75, 0.40, 0.55, 0.22),
    NKProvinceSpec("North_Hwanghae", 38.5086, 126.1356, 2.35, 0.45, 0.42, 0.30),
    NKProvinceSpec("Kangwon", 39.1528, 127.4436, 1.85, 0.46, 0.35, 0.32),
    NKProvinceSpec("Chagang", 40.9695, 126.5852, 1.45, 0.42, 0.22, 0.48),
    NKProvinceSpec("Ryanggang", 41.4068, 128.1778, 1.05, 0.36, 0.38, 0.25),
)

# Structural multi-modal log-linear elasticities (sum = 1.00 for scale homogeneity)
TRUE_MULTIMODAL_WEIGHTS = {
    "intercept": 0.42,
    "psi_ntl": 0.34,
    "psi_builtup": 0.32,
    "psi_ndvi": 0.16,
    "psi_thermal": 0.18,
    "noise_sd": 0.038,
}


def generate_calibration_panel(
    start_year: int = 2012,
    end_year: int = 2025,
    seed: int = 20261231,
) -> pd.DataFrame:
    """Generate 10-country x 14-year calibration panel (N = 140)."""
    rng = np.random.default_rng(seed)
    years = np.arange(start_year, end_year + 1)
    w = TRUE_MULTIMODAL_WEIGHTS

    rows: list[dict[str, float | int | str]] = []
    for spec in CALIBRATION_COUNTRIES:
        # Base latent economic scale drives correlated satellite proxies
        base_scale = spec.gdp0_usd_bn
        for idx, yr in enumerate(years):
            covid_dip = -0.045 if yr == 2020 else (0.015 if yr == 2021 else 0.0)
            scale = base_scale * float(np.exp(spec.growth_rate * idx + covid_dip + rng.normal(0.0, 0.018)))

            ntl = max(0.05, scale * spec.ntl_efficiency * float(np.exp(rng.normal(0.0, 0.09))))
            builtup = max(0.05, scale * 1.10 * float(np.exp(rng.normal(0.0, 0.05))))
            ndvi = max(0.05, scale * (0.8 + spec.agri_share) * float(np.exp(rng.normal(0.0, 0.07))))
            thermal = max(0.05, scale * (1.2 - spec.agri_share) * float(np.exp(rng.normal(0.0, 0.08))))

            log_gdp = (
                w["intercept"]
                + w["psi_ntl"] * np.log(ntl)
                + w["psi_builtup"] * np.log(builtup)
                + w["psi_ndvi"] * np.log(ndvi)
                + w["psi_thermal"] * np.log(thermal)
                + float(rng.normal(0.0, w["noise_sd"]))
            )
            gdp_usd_bn = float(np.exp(log_gdp))

            rows.append(
                {
                    "country": spec.country,
                    "year": int(yr),
                    "gdp_usd_bn": gdp_usd_bn,
                    "log_gdp": float(log_gdp),
                    "ntl_radiance": float(ntl),
                    "builtup_idx": float(builtup),
                    "ndvi_crop_idx": float(ndvi),
                    "thermal_ind_idx": float(thermal),
                    "log_ntl": float(np.log(ntl)),
                    "log_builtup": float(np.log(builtup)),
                    "log_ndvi": float(np.log(ndvi)),
                    "log_thermal": float(np.log(thermal)),
                }
            )
    return pd.DataFrame(rows)


def generate_nk_provincial_panel(
    start_year: int = 2012,
    end_year: int = 2025,
    seed: int = 20261232,
) -> pd.DataFrame:
    """Generate North Korea 10-province x 14-year panel (N = 140) with shock regimes."""
    rng = np.random.default_rng(seed)
    years = np.arange(start_year, end_year + 1)
    w = TRUE_MULTIMODAL_WEIGHTS

    # Annual macroeconomic shock multipliers reflecting major North Korean regimes
    macro_path = {
        2012: 1.00,
        2013: 1.015,
        2014: 1.028,
        2015: 1.032,
        2016: 1.068,  # pre-sanctions expansion
        2017: 1.030,  # UNSCR 2371/2375/2397 sanctions hit
        2018: 0.988,  # full sanctions impact
        2019: 0.994,  # modest stabilization
        2020: 0.946,  # COVID-19 total border closure
        2021: 0.942,  # prolonged border closure
        2022: 0.945,  # gradual freight resumption
        2023: 0.978,  # China-Russia trade & construction rebound
        2024: 1.012,  # continued rebound
        2025: 1.038,  # 2025 frontier estimate
    }

    rows: list[dict[str, float | int | str]] = []
    for p in NK_PROVINCES:
        for yr in years:
            # Pyongyang buffers shocks via state allocation; rural provinces face deeper NTL rationing
            shock = macro_path[int(yr)]
            if p.province == "Pyongyang":
                eff_shock = 1.0 + 0.65 * (shock - 1.0) + 0.008 * (yr - start_year)
            else:
                eff_shock = shock

            latent_scale = p.gdp0_usd_bn * eff_shock * float(np.exp(rng.normal(0.0, 0.015)))

            # NTL suffers severe power-rationing attenuation (Darkness Floor), especially during sanctions/COVID
            sanction_power_cut = 0.86 if yr in (2018, 2019, 2020, 2021, 2022) else 1.0
            ntl_obs = max(
                0.02,
                latent_scale * p.ntl_rationing_factor * sanction_power_cut * float(np.exp(rng.normal(0.0, 0.05))),
            )
            # Daytime indicators remain uncensored by nighttime power blackouts
            builtup_obs = max(0.05, latent_scale * 1.12 * float(np.exp(rng.normal(0.0, 0.03))))
            ndvi_obs = max(0.05, latent_scale * (0.85 + p.agri_weight) * float(np.exp(rng.normal(0.0, 0.04))))
            thermal_obs = max(0.05, latent_scale * (0.75 + p.industrial_weight) * float(np.exp(rng.normal(0.0, 0.05))))

            # Uncensored true underlying output (what NTL would reflect without power rationing)
            ntl_unattenuated = latent_scale * 0.95
            log_true_gdp = (
                w["intercept"]
                + w["psi_ntl"] * np.log(ntl_unattenuated)
                + w["psi_builtup"] * np.log(builtup_obs)
                + w["psi_ndvi"] * np.log(ndvi_obs)
                + w["psi_thermal"] * np.log(thermal_obs)
            )
            true_gdp_bn = float(np.exp(log_true_gdp))
            # BOK-style official proxy typically tracks slightly conservatively relative to informal markets
            bok_proxy_bn = true_gdp_bn * float(0.92 + rng.normal(0.0, 0.01))

            rows.append(
                {
                    "province": p.province,
                    "lat": p.lat,
                    "lon": p.lon,
                    "year": int(yr),
                    "ntl_rationing_factor": p.ntl_rationing_factor,
                    "agri_weight": p.agri_weight,
                    "ntl_radiance": float(ntl_obs),
                    "builtup_idx": float(builtup_obs),
                    "ndvi_crop_idx": float(ndvi_obs),
                    "thermal_ind_idx": float(thermal_obs),
                    "log_ntl": float(np.log(ntl_obs)),
                    "log_builtup": float(np.log(builtup_obs)),
                    "log_ndvi": float(np.log(ndvi_obs)),
                    "log_thermal": float(np.log(thermal_obs)),
                    "latent_real_gdp_bn": true_gdp_bn,
                    "bok_benchmark_bn": bok_proxy_bn,
                }
            )
    return pd.DataFrame(rows)


def save_panels(data_dir: Path | str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    cal = generate_calibration_panel()
    nk = generate_nk_provincial_panel()
    cal.to_csv(out / "calibration_panel.csv", index=False)
    nk.to_csv(out / "nk_provincial_panel.csv", index=False)
    return cal, nk


if __name__ == "__main__":
    cal, nk = save_panels()
    print(f"Saved calibration panel ({len(cal)} rows) and NK provincial panel ({len(nk)} rows).")
