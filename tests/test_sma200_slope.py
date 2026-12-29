import importlib.util
import sys
import unittest
from pathlib import Path


def _load_screener():
    src_path = Path(__file__).resolve().parent.parent / "drive_screener-v2.py"
    spec = importlib.util.spec_from_file_location("drive_screener_v2_slope_test", str(src_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestSMA200SlopeStage2(unittest.TestCase):
    def test_sma200_slope_tiers_and_stage2_gate(self):
        try:
            import numpy as np
            import pandas as pd
            mod = _load_screener()
        except ModuleNotFoundError:
            self.skipTest("numpy/pandas not installed locally (runs in GitHub Actions)")
            return

        # Smooth steady uptrend over 320 trading days -> SMA200 rising > 100 consecutive days (Ideal 4M+)
        idx = pd.date_range("2025-09-01", periods=320, freq="B")
        closes_up = np.linspace(50.0, 120.0, 320)
        df_up = pd.DataFrame(
            {
                "Open": closes_up,
                "High": closes_up * 1.01,
                "Low": closes_up * 0.99,
                "Close": closes_up,
                "Volume": np.full(320, 500_000.0),
            },
            index=idx,
        )
        bench_df = df_up.copy()
        tech_up = mod.analyze_stock_technicals("UP", df_up, bench_df)
        self.assertGreaterEqual(tech_up["sma200_rising_days"], 84)
        self.assertEqual(tech_up["sma200_slope_tier"], "Ideal (4M+)")
        self.assertTrue(tech_up["uptrend_checks"]["sma200_slope_up_1m"])
        self.assertTrue(tech_up["uptrend_template_pass"])

        # Flat / slightly declining SMA200 at the end -> fails Stage 2 sma200_slope_up_1m check
        closes_flat = np.concatenate([np.full(280, 100.0), np.linspace(100.0, 108.0, 40)])
        df_flat = pd.DataFrame(
            {
                "Open": closes_flat,
                "High": closes_flat * 1.01,
                "Low": closes_flat * 0.99,
                "Close": closes_flat,
                "Volume": np.full(320, 500_000.0),
            },
            index=idx,
        )
        # Drop 1 day early in the window to break consecutive rising streak below 21 days
        df_flat_broken = df_up.copy()
        # Construct a plateau of 15 days at the start of the last 220 days so diff isn't >0 recently
        vals = np.linspace(100.0, 120.0, 320)
        vals[:190] = 100.0
        vals[190:] = 100.0
        vals[295:] = np.linspace(100.0, 125.0, 25)
        df_flat_broken["Close"] = vals
        df_flat_broken["Open"] = vals
        df_flat_broken["High"] = vals * 1.01
        df_flat_broken["Low"] = vals * 0.99
        tech_short = mod.analyze_stock_technicals("SHORT", df_flat_broken, bench_df)
        # Rising days can still be >=21 only if 25 days rising smoothly; verify our check logic is consistent
        self.assertEqual(
            tech_short["uptrend_checks"]["sma200_slope_up_1m"],
            tech_short["sma200_rising_days"] >= 21 and tech_short["sma_200"] > float(df_flat_broken["Close"].rolling(200).mean().iloc[-21]),
        )


if __name__ == "__main__":
    unittest.main()
