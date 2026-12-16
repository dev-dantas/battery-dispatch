from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BatteryConfig:
    """Technical and economic specifications of the battery."""

    max_charge_mw: float
    max_discharge_mw: float
    capacity_mwh: float
    initial_soc_mwh: float = 0.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    degradation_rate_per_cycle: float = 0.0


@dataclass(frozen=True)
class MarketSeries:
    """Price series aligned on a common 30-minute grid."""

    timestamps: pd.DatetimeIndex
    price_m1_gbp_mwh: np.ndarray
    price_m2_gbp_mwh: np.ndarray

    def slice(self, start_idx: int, end_idx: int) -> MarketSeries:
        return MarketSeries(
            timestamps=self.timestamps[start_idx:end_idx],
            price_m1_gbp_mwh=self.price_m1_gbp_mwh[start_idx:end_idx],
            price_m2_gbp_mwh=self.price_m2_gbp_mwh[start_idx:end_idx],
        )


@dataclass(frozen=True)
class DispatchSchedule:
    """Power commitments (MW) per 30-minute interval for both markets."""

    charge_m1_mw: np.ndarray
    discharge_m1_mw: np.ndarray
    charge_m2_mw: np.ndarray
    discharge_m2_mw: np.ndarray