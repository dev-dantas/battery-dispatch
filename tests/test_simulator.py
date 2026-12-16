import unittest
import numpy as np
import pandas as pd

from battery_dispatch.models import BatteryConfig, MarketSeries
from battery_dispatch.simulator import run_rolling_simulation


class TestSimulator(unittest.TestCase):
    def test_rolling_simulation_updates_degradation_and_profit(self) -> None:
        config = BatteryConfig(
            max_charge_mw=2.0,
            max_discharge_mw=2.0,
            capacity_mwh=4.0,
            initial_soc_mwh=0.0,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            degradation_rate_per_cycle=0.01,  # 1%/cycle to make degradation visible in the test
        )
        timestamps = pd.date_range("2020-01-01 00:00:00", periods=96, freq="30min")
        # Simple daily pattern: low prices in the early morning, high prices in the late afternoon
        daily_p1 = np.array([10.0] * 12 + [40.0] * 20 + [120.0] * 8 + [35.0] * 8)
        daily_p2 = np.repeat(daily_p1.reshape(24, 2).mean(axis=1), 2)
        series = MarketSeries(
            timestamps=timestamps,
            price_m1_gbp_mwh=np.tile(daily_p1, 2),
            price_m2_gbp_mwh=np.tile(daily_p2, 2),
        )

        df, summary = run_rolling_simulation(series=series, config=config, window_steps=48)
        self.assertEqual(len(df), 96)
        self.assertGreater(summary.total_profit_gbp, 0.0)
        self.assertGreater(summary.estimated_cycles, 0.0)
        self.assertLess(summary.final_capacity_mwh, config.capacity_mwh)


if __name__ == "__main__":
    unittest.main()