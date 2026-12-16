from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from battery_dispatch.models import BatteryConfig, DispatchSchedule, MarketSeries
from battery_dispatch.optimizer import optimize_window


@dataclass(frozen=True)
class SimulationSummary:
    """Aggregated simulation metrics."""

    total_profit_gbp: float
    revenue_m1_gbp: float
    revenue_m2_gbp: float
    total_charged_mwh: float
    total_discharged_mwh: float
    estimated_cycles: float
    final_capacity_mwh: float


def _verify_schedule_and_replay(
    series: MarketSeries,
    schedule: DispatchSchedule,
    config: BatteryConfig,
    initial_soc_mwh: float,
    active_capacity_mwh: float,
    dt_hours: float = 0.5,
    tol: float = 1e-6,
    warn_on_simultaneous_loading: bool = True,
) -> tuple[pd.DataFrame, float, float]:
    """Validates physical/market limits and reconstructs the SoC and cash flows step by step."""
    n = len(series.timestamps)
    c1 = schedule.charge_m1_mw
    d1 = schedule.discharge_m1_mw
    c2 = schedule.charge_m2_mw
    d2 = schedule.discharge_m2_mw

    if not (len(c1) == len(d1) == len(c2) == len(d2) == n):
        raise ValueError("The dimensions of the schedule do not correspond to the time series.")

    # Check schedule availability (pairs of 30-minute time slots) at Market 2
    for h in range(n // 2):
        if abs(c2[2 * h] - c2[2 * h + 1]) > tol or abs(d2[2 * h] - d2[2 * h + 1]) > tol:
            raise ValueError(f"Violation of the Market 2 time commitment at hour {h}.")

    soc = initial_soc_mwh
    records: list[dict[str, float | pd.Timestamp]] = []
    discharged_grid_mwh = 0.0

    for i in range(n):
        tot_chg = float(c1[i] + c2[i])
        tot_dis = float(d1[i] + d2[i])

        if tot_chg > config.max_charge_mw + tol:
            raise ValueError(f"Maximum load limit exceeded in {series.timestamps[i]}.")
        if tot_dis > config.max_discharge_mw + tol:
            raise ValueError(f"Maximum discharge limit exceeded in {series.timestamps[i]}.")
        if warn_on_simultaneous_loading and tot_chg > tol and tot_dis > tol:
            warnings.warn(
                f"Simultaneous charging and discharging in {series.timestamps[i]} "
                "(consider using MILP with a binary variable if this occurs).",
                UserWarning,
                stacklevel=2,
            )

        soc_next = (
            soc
            + dt_hours * config.charge_efficiency * tot_chg
            - (dt_hours / config.discharge_efficiency) * tot_dis
        )
        if soc_next < -tol or soc_next > active_capacity_mwh + tol:
            raise ValueError(f"Out-of-bounds SoC in {series.timestamps[i]}: {soc_next:.4f} MWh.")

        soc = float(np.clip(soc_next, 0.0, active_capacity_mwh))
        cf_m1 = float(dt_hours * series.price_m1_gbp_mwh[i] * (d1[i] - c1[i]))
        cf_m2 = float(dt_hours * series.price_m2_gbp_mwh[i] * (d2[i] - c2[i]))
        discharged_grid_mwh += dt_hours * tot_dis

        records.append(
            {
                "timestamp": series.timestamps[i],
                "charge_m1_mw": float(c1[i]),
                "discharge_m1_mw": float(d1[i]),
                "charge_m2_mw": float(c2[i]),
                "discharge_m2_mw": float(d2[i]),
                "soc_mwh": soc,
                "cashflow_m1_gbp": cf_m1,
                "cashflow_m2_gbp": cf_m2,
                "cashflow_total_gbp": cf_m1 + cf_m2,
            }
        )

    return pd.DataFrame(records), soc, discharged_grid_mwh


def run_rolling_simulation(
    series: MarketSeries,
    config: BatteryConfig,
    window_steps: int = 48,
    dt_hours: float = 0.5,
    warn_on_simultaneous_loading: bool = True,
) -> tuple[pd.DataFrame, SimulationSummary]:
    """Performs window-based optimization (ex.: 48 steps = 1 day) with degradation update."""
    total_steps = len(series.price_m1_gbp_mwh)
    soc = config.initial_soc_mwh
    active_capacity = config.capacity_mwh
    cumulative_cycles = 0.0
    all_frames: list[pd.DataFrame] = []

    for start in range(0, total_steps, window_steps):
        end = min(start + window_steps, total_steps)
        if (end - start) % 2 != 0:
            end -= 1
        if end <= start:
            break

        window = series.slice(start, end)
        schedule = optimize_window(
            series=window,
            config=config,
            initial_soc_mwh=soc,
            active_capacity_mwh=active_capacity,
            dt_hours=dt_hours,
        )
        df_win, soc, discharged_mwh = _verify_schedule_and_replay(
            series=window,
            schedule=schedule,
            config=config,
            initial_soc_mwh=soc,
            active_capacity_mwh=active_capacity,
            dt_hours=dt_hours,
            warn_on_simultaneous_loading=warn_on_simultaneous_loading,
        )
        all_frames.append(df_win)

        # Daily/per-window update of degraded capacity based on discharged energy
        win_cycles = discharged_mwh / config.capacity_mwh
        cumulative_cycles += win_cycles
        active_capacity = max(
            0.0, active_capacity * (1.0 - config.degradation_rate_per_cycle * win_cycles)
        )

    full_df = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    rev_m1 = float(full_df["cashflow_m1_gbp"].sum()) if not full_df.empty else 0.0
    rev_m2 = float(full_df["cashflow_m2_gbp"].sum()) if not full_df.empty else 0.0
    charged_mwh = (
        float(dt_hours * (full_df["charge_m1_mw"].sum() + full_df["charge_m2_mw"].sum()))
        if not full_df.empty
        else 0.0
    )
    discharged_mwh_total = (
        float(dt_hours * (full_df["discharge_m1_mw"].sum() + full_df["discharge_m2_mw"].sum()))
        if not full_df.empty
        else 0.0
    )

    summary = SimulationSummary(
        total_profit_gbp=rev_m1 + rev_m2,
        revenue_m1_gbp=rev_m1,
        revenue_m2_gbp=rev_m2,
        total_charged_mwh=charged_mwh,
        total_discharged_mwh=discharged_mwh_total,
        estimated_cycles=cumulative_cycles,
        final_capacity_mwh=active_capacity,
    )
    return full_df, summary


def export_schedule_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Export the detailed calendar to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path