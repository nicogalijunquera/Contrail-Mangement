"""Transparent energy-forcing comparison for exploratory contrail studies.

The conversion is a simplified GWP-style estimate based on Teoh et al. (2024).
It is not an Earth-system model and must not be read as a definitive climate
outcome for an individual flight.
"""

import numpy as np
import pandas as pd

from fuel_analysis import UK_2026_AVIATION_TURBINE_FUEL_CO2_KG_PER_KG

SECONDS_PER_YEAR = 365 * 24 * 60 * 60
EARTH_SURFACE_M2 = 5.101e14
AGWP_CO2 = {20: 2.39e-14, 100: 88.0e-15}
ERF_RF_RANGE = (0.21, 0.59)
ERF_RF_CENTRAL = 0.42


def assess_climate_scenarios(
    cocip_summary: pd.DataFrame,
    fuel_summary: pd.DataFrame,
    *,
    horizon_years: int = 100,
    co2_factor_kg_per_kg_fuel: float = UK_2026_AVIATION_TURBINE_FUEL_CO2_KG_PER_KG,
) -> pd.DataFrame:
    """Join CoCiP energy forcing and OpenAP fuel results per scenario.

    Positive avoided forcing means the candidate has lower (more cooling or
    less warming) CoCiP EF than baseline. ERF/RF sensitivity is propagated as
    an interval only; weather and model uncertainty are not included.
    """
    if horizon_years not in AGWP_CO2:
        raise ValueError("Choose a supported climate horizon: 20 or 100 years.")
    if not np.isfinite(co2_factor_kg_per_kg_fuel) or co2_factor_kg_per_kg_fuel <= 0:
        raise ValueError("The fuel CO2 factor must be finite and positive.")
    ef_required = {"scenario", "total_ef_j"}
    fuel_required = {"scenario", "estimated_fuel_burn_kg"}
    if missing := sorted(ef_required.difference(cocip_summary.columns)):
        raise ValueError(f"CoCiP summary is missing columns: {missing}")
    if missing := sorted(fuel_required.difference(fuel_summary.columns)):
        raise ValueError(f"Fuel summary is missing columns: {missing}")
    if cocip_summary["scenario"].duplicated().any() or fuel_summary["scenario"].duplicated().any():
        raise ValueError("Each summary must contain exactly one row per scenario.")
    ef = cocip_summary.set_index("scenario")["total_ef_j"].astype(float)
    fuel = fuel_summary.set_index("scenario")["estimated_fuel_burn_kg"].astype(float)
    if "baseline" not in ef or "baseline" not in fuel:
        raise ValueError("Both summaries must include a baseline scenario.")
    if set(ef.index) != set(fuel.index):
        raise ValueError("CoCiP and fuel summaries must contain matching scenarios.")
    if not np.isfinite(ef.to_numpy()).all() or not np.isfinite(fuel.to_numpy()).all():
        raise ValueError("Climate inputs must be finite.")
    if (fuel < 0).any():
        raise ValueError("Estimated fuel burn cannot be negative.")

    co2_energy_j_per_kg = AGWP_CO2[horizon_years] * SECONDS_PER_YEAR * EARTH_SURFACE_M2
    baseline_ef = float(ef["baseline"])
    baseline_fuel = float(fuel["baseline"])
    rows = []
    for scenario in ef.index:
        delta_ef = baseline_ef - float(ef[scenario])
        avoided_co2e_central = delta_ef * ERF_RF_CENTRAL / co2_energy_j_per_kg
        avoided_co2e_bounds = sorted(
            delta_ef * value / co2_energy_j_per_kg for value in ERF_RF_RANGE
        )
        additional_fuel = float(fuel[scenario]) - baseline_fuel
        additional_co2 = additional_fuel * co2_factor_kg_per_kg_fuel
        rows.append({
            "scenario": scenario,
            "horizon_years": horizon_years,
            "contrail_ef_change_vs_baseline_j": float(ef[scenario]) - baseline_ef,
            "avoided_contrail_co2e_kg_central": avoided_co2e_central,
            "avoided_contrail_co2e_kg_low": avoided_co2e_bounds[0],
            "avoided_contrail_co2e_kg_high": avoided_co2e_bounds[1],
            "additional_fuel_kg": additional_fuel,
            "additional_combustion_co2_kg": additional_co2,
            "net_co2e_change_kg_central": additional_co2 - avoided_co2e_central,
            "net_co2e_change_kg_low": additional_co2 - avoided_co2e_bounds[1],
            "net_co2e_change_kg_high": additional_co2 - avoided_co2e_bounds[0],
        })
    return pd.DataFrame(rows)
