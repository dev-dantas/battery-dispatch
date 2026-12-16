from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from battery_dispatch.models import BatteryConfig, DispatchSchedule, MarketSeries


# Solves a time window problem via LP (HiGHS) to maximize revenue
def optimize_window(
    series: MarketSeries,
    config: BatteryConfig,
    initial_soc_mwh: float,
    active_capacity_mwh: float,
    dt_hours: float = 0.5,
    tie_breaker_penalty: float = 1e-4,
) -> DispatchSchedule:
    steps = len(series.price_m1_gbp_mwh)
    if steps == 0:
        raise ValueError("The time window cannot be empty.")
    if steps % 2 != 0:
        raise ValueError("The window must have an even number of 30-minute intervals for Market 2.")

    p1 = series.price_m1_gbp_mwh
    p2 = series.price_m2_gbp_mwh
    n_vars = 5 * steps

    # Variables in x:
    # [0:steps]       -> c1 (MW)
    # [steps:2*steps] -> d1 (MW)
    # [2*steps:3*steps] -> c2 (MW)
    # [3*steps:4*steps] -> d2 (MW)
    # [4*steps:5*steps] -> soc (MWh at the end of the interval)
    c = np.zeros(n_vars)
    c[0:steps] = dt_hours * (p1 + tie_breaker_penalty)
    c[steps : 2 * steps] = -dt_hours * (p1 - tie_breaker_penalty)
    c[2 * steps : 3 * steps] = dt_hours * (p2 + tie_breaker_penalty)
    c[3 * steps : 4 * steps] = -dt_hours * (p2 - tie_breaker_penalty)

    A_eq: list[np.ndarray] = []
    b_eq: list[float] = []

    # Energy balance (SoC) at each step t
    for t in range(steps):
        row = np.zeros(n_vars)
        row[4 * steps + t] = 1.0
        if t > 0:
            row[4 * steps + t - 1] = -1.0
        row[t] = -dt_hours * config.charge_efficiency
        row[2 * steps + t] = -dt_hours * config.charge_efficiency
        row[steps + t] = dt_hours / config.discharge_efficiency
        row[3 * steps + t] = dt_hours / config.discharge_efficiency
        A_eq.append(row)
        b_eq.append(initial_soc_mwh if t == 0 else 0.0)

    # Market 2 hourly commitment: equal power in both 30-minute intervals of each hour
    for h in range(steps // 2):
        for base in (2 * steps, 3 * steps):
            row = np.zeros(n_vars)
            row[base + 2 * h] = 1.0
            row[base + 2 * h + 1] = -1.0
            A_eq.append(row)
            b_eq.append(0.0)

    # Shared loading and unloading limits by interval
    A_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for t in range(steps):
        r_chg = np.zeros(n_vars)
        r_chg[t] = 1.0
        r_chg[2 * steps + t] = 1.0
        A_ub.append(r_chg)
        b_ub.append(config.max_charge_mw)

        r_dis = np.zeros(n_vars)
        r_dis[steps + t] = 1.0
        r_dis[3 * steps + t] = 1.0
        A_ub.append(r_dis)
        b_ub.append(config.max_discharge_mw)

    bounds = (
        [(0.0, config.max_charge_mw)] * steps
        + [(0.0, config.max_discharge_mw)] * steps
        + [(0.0, config.max_charge_mw)] * steps
        + [(0.0, config.max_discharge_mw)] * steps
        + [(0.0, active_capacity_mwh)] * steps
    )

    res = linprog(
        c,
        A_ub=np.array(A_ub),
        b_ub=np.array(b_ub),
        A_eq=np.array(A_eq),
        b_eq=np.array(b_eq),
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"The LP optimizer failed: {res.message}")

    x = res.x
    return DispatchSchedule(
        charge_m1_mw=x[0:steps],
        discharge_m1_mw=x[steps : 2 * steps],
        charge_m2_mw=x[2 * steps : 3 * steps],
        discharge_m2_mw=x[3 * steps : 4 * steps],
    )