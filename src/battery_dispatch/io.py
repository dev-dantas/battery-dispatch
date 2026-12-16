from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from battery_dispatch.models import BatteryConfig, MarketSeries


def load_battery_config(path: str | Path, initial_soc_mwh: float = 0.0) -> BatteryConfig:
    """Loads the battery parameters from the specifications file."""
    xls = pd.ExcelFile(path)
    df = pd.read_excel(path, sheet_name=xls.sheet_names[0])
    params = dict(zip(df.iloc[:, 0], df["Values"]))

    # In the provided file, the efficiencies indicate the fraction lost during charging/discharging.
    charge_loss = float(params["Battery charging efficiency"])
    discharge_loss = float(params["Battery discharging efficiency"])
    deg_pct = float(params["Storage volume degradation rate"])

    return BatteryConfig(
        max_charge_mw=float(params["Max charging rate"]),
        max_discharge_mw=float(params["Max discharging rate"]),
        capacity_mwh=float(params["Max storage volume"]),
        initial_soc_mwh=initial_soc_mwh,
        charge_efficiency=1.0 - charge_loss,
        discharge_efficiency=1.0 - discharge_loss,
        degradation_rate_per_cycle=deg_pct / 100.0,
    )


def load_aligned_market_series(path: str | Path) -> MarketSeries:
    """Loads the half-hourly (Market 1) and hourly (Market 2) data into a 30-minute grid."""
    df_hh = pd.read_excel(path, sheet_name="Half-hourly data")
    df_hr = pd.read_excel(path, sheet_name="Hourly data")

    ts = pd.DatetimeIndex(pd.to_datetime(df_hh.iloc[:, 0]))
    price_m1 = df_hh.iloc[:, 1].to_numpy(dtype=float)

    hour_buckets = pd.to_datetime(df_hr.iloc[:, 0]).dt.floor("h")
    hr_lookup = dict(zip(hour_buckets, df_hr.iloc[:, 1].to_numpy(dtype=float)))
    price_m2 = ts.floor("h").map(hr_lookup).to_numpy(dtype=float)


    if len(price_m1) != len(price_m2) or np.isnan(price_m2).any():
        raise ValueError("Failed to align the half-hourly and hourly price series.")

    return MarketSeries(
        timestamps=ts,
        price_m1_gbp_mwh=price_m1,
        price_m2_gbp_mwh=price_m2,
    )