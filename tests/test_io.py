import unittest
from pathlib import Path
import numpy as np

from battery_dispatch.io import load_aligned_market_series, load_battery_config


class TestIO(unittest.TestCase):
    def test_load_battery_config(self) -> None:
        cfg = load_battery_config(Path("data/Attachment 1.xlsx"))
        self.assertAlmostEqual(cfg.max_charge_mw, 2.0)
        self.assertAlmostEqual(cfg.max_discharge_mw, 2.0)
        self.assertAlmostEqual(cfg.capacity_mwh, 4.0)
        self.assertAlmostEqual(cfg.charge_efficiency, 0.95)
        self.assertAlmostEqual(cfg.discharge_efficiency, 0.95)
        self.assertAlmostEqual(cfg.degradation_rate_per_cycle, 1e-5)

    def test_load_aligned_market_series(self) -> None:
        series = load_aligned_market_series(Path("data/Attachment 2.xlsx"))
        self.assertEqual(len(series.price_m1_gbp_mwh), 52608)
        self.assertEqual(len(series.price_m2_gbp_mwh), 52608)
        self.assertFalse(np.isnan(series.price_m2_gbp_mwh).any())


if __name__ == "__main__":
    unittest.main()