"""Fuel-use calculations for flight trajectory data."""

import numpy as np
from numpy.typing import ArrayLike

UK_2026_AVIATION_TURBINE_FUEL_CO2_KG_PER_KG = 3.14967


def integrate_fuel_burn_kg(time_seconds: ArrayLike, fuel_flow_kg_s: ArrayLike) -> float:
    """Integrate fuel-flow rates over strictly increasing timestamps.

    The trapezoidal rule uses each interval's actual duration, so timestamps
    do not need to be evenly spaced.
    """
    times = np.asarray(time_seconds, dtype=np.float64)
    fuel_flow = np.asarray(fuel_flow_kg_s, dtype=np.float64)

    if times.ndim != 1 or fuel_flow.ndim != 1:
        raise ValueError("Timestamps and fuel-flow values must be one-dimensional.")
    if times.size != fuel_flow.size:
        raise ValueError("Timestamps and fuel-flow values must have equal lengths.")
    if times.size < 2:
        raise ValueError("At least two timestamped fuel-flow values are required.")
    if not np.isfinite(times).all() or not np.isfinite(fuel_flow).all():
        raise ValueError("Timestamps and fuel-flow values must be finite.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")
    if np.any(fuel_flow < 0):
        raise ValueError("Fuel-flow values cannot be negative.")

    interval_seconds = np.diff(times)
    mean_flow = (fuel_flow[:-1] + fuel_flow[1:]) / 2
    return float(np.sum(mean_flow * interval_seconds))


def estimate_combustion_co2_kg(
    fuel_burn_kg: float,
    factor_kg_co2_per_kg_fuel: float = UK_2026_AVIATION_TURBINE_FUEL_CO2_KG_PER_KG,
) -> float:
    """Estimate direct combustion CO2 from fuel mass and an explicit factor."""
    if not np.isfinite(fuel_burn_kg) or fuel_burn_kg < 0:
        raise ValueError("Fuel burn must be a finite, non-negative mass in kg.")
    if not np.isfinite(factor_kg_co2_per_kg_fuel) or factor_kg_co2_per_kg_fuel <= 0:
        raise ValueError("The CO2 emission factor must be finite and positive.")

    return float(fuel_burn_kg * factor_kg_co2_per_kg_fuel)
