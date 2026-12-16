import unittest
import numpy as np
import pandas as pd

from battery_dispatch.models import BatteryConfig, MarketSeries
from battery_dispatch.optimizer import optimize_window


class TestOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BatteryConfig(
            max_charge_mw=2.0,
            max_discharge_mw=2.0,
            capacity_mwh=4.0,
            initial_soc_mwh=0.0,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            degradation_rate_per_cycle=1e-5,
        )

    def test_hourly_commitment_and_power_caps(self) -> None:
        timestamps = pd.date_range("2020-01-01 00:00:00", periods=4, freq="30min")
        p1 = np.array([10.0, 80.0, 15.0, 70.0])
        p2 = np.array([20.0, 20.0, 60.0, 60.0])
        series = MarketSeries(timestamps=timestamps, price_m1_gbp_mwh=p1, price_m2_gbp_mwh=p2)

        schedule = optimize_window(
            series=series,
            config=self.config,
            initial_soc_mwh=0.0,
            active_capacity_mwh=4.0,
        )

        # Market 2 must maintain equal power output across each pair of 30-minute intervals
        self.assertAlmostEqual(schedule.charge_m2_mw[0], schedule.charge_m2_mw[1])
        self.assertAlmostEqual(schedule.discharge_m2_mw[0], schedule.discharge_m2_mw[1])
        self.assertAlmostEqual(schedule.charge_m2_mw[2], schedule.charge_m2_mw[3])
        self.assertAlmostEqual(schedule.discharge_m2_mw[2], schedule.discharge_m2_gbp_mwh[3] if hasattr(schedule, "discharge_m2_gbp_mwh") else schedule.discharge_m2_mw[3])

        # Combined charge and discharge limits per interval
        total_charge = schedule.charge_m1_mw + schedule.charge_m2_mw
        total_discharge = schedule.discharge_m1_mw + schedule.discharge_m2_mw
        self.assertTrue(np.all(total_charge <= self.config.max_charge_mw + 1e-7))
        self.assertTrue(np.all(total_discharge <= self.config.max_discharge_mw + 1e-7))
        self.assertTrue(np.all((total_charge > 1e-7) + (total_discharge > 1e-7) <= 1))

    def test_soc_respects_capacity_bounds(self) -> None:
        timestamps = pd.date_range("2020-01-01 00:00:00", periods=6, freq="30min")
        p1 = np.array([5.0, 10.0, 100.0, 90.0, 10.0, 50.0])
        p2 = np.full(6, 20.0)
        series = MarketSeries(timestamps=timestamps, price_m1_gbp_mwh=p1, price_m2_gbp_mwh=p2)

        schedule = optimize_window(
            series=series,
            config=self.config,
            initial_soc_mwh=1.0,
            active_capacity_mwh=4.0,
        )

        soc = 1.0
        dt = 0.5
        for i in range(6):
            tot_c = schedule.charge_m1_mw[i] + schedule.charge_m2_mw[i]
            tot_d = schedule.discharge_m1_mw[i] + schedule.discharge_m2_mw[i]
            soc = soc + dt * self.config.charge_efficiency * tot_c - (dt / self.config.discharge_efficiency) * tot_d
            self.assertGreaterEqual(soc, -1e-6)
            self.assertLessEqual(soc, 4.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()