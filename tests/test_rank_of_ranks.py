"""Unit tests for the 4-pillar Rank-of-Ranks RS Rating algorithm in drive_screener-v2.py."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


def _load_screener_module():
    path = Path(__file__).resolve().parent.parent / "drive_screener-v2.py"
    spec = importlib.util.spec_from_file_location("drive_screener_v2", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestRankOfRanksRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_screener_module()

    def test_pillar1_peer_pool_classification(self):
        classify = self.mod._classify_and_normalize_us_symbol
        self.assertEqual(classify("NVDA", "NVIDIA Corporation Common Stock", is_nasdaq=True, etf_flag=False), ("NVDA", "STOCK"))
        self.assertEqual(classify("BRK.B", "Berkshire Hathaway Inc. Class B", is_nasdaq=False, etf_flag=False), ("BRK-B", "STOCK"))
        self.assertEqual(classify("QQQ", "Invesco QQQ Trust", is_nasdaq=True, etf_flag=True), ("QQQ", "ETF"))
        self.assertEqual(classify("SMH", "VanEck Semiconductor ETF", is_nasdaq=True, etf_flag=True), ("SMH", "ETF"))
        self.assertEqual(classify("ABCD", "Alpha Beta Acquisition Corp. Class A", is_nasdaq=True, etf_flag=False), ("ABCD", "SPAC"))
        self.assertEqual(classify("XYZW", "Example Corp Warrants", is_nasdaq=True, etf_flag=False), (None, None))
        self.assertEqual(classify("BAC$P", "Bank of America Preferred", is_nasdaq=False, etf_flag=False), (None, None))
        self.assertEqual(classify("TESTW", "Five Letter Nasdaq Warrant", is_nasdaq=True, etf_flag=False), (None, None))

    def test_pillar2_weights_sum_to_one(self):
        weights = self.mod.RS_HORIZON_WEIGHTS
        for horizon, spec in weights.items():
            total = sum(w for _, w in spec)
            self.assertAlmostEqual(total, 1.0, places=6, msg=f"{horizon} weights must sum to 1.0")
        # 12M must balance 1M-3M = 50% and 6M-12M = 50%
        near_12m = sum(w for lb, w in weights["12m"] if lb <= 63)
        far_12m = sum(w for lb, w in weights["12m"] if lb > 63)
        self.assertAlmostEqual(near_12m, 0.50, places=6)
        self.assertAlmostEqual(far_12m, 0.50, places=6)

    def test_pillar3_and_pillar4_outlier_resistance_and_stepdown(self):
        """
        Verify that a +500% past outlier that drops -40% in the last month:
          1) Cannot stay pinned at RS 99 (drops well below a steady uptrend leader)
          2) Shows a visible step-down rolling RS trajectory and triggers Step-Down Warning
        """
        rng = np.random.default_rng(7)
        dates = pd.bdate_range(end="2026-12-24", periods=340)
        n = len(dates)

        prices = {}
        # 48 background peers spanning gentle downtrends to moderate uptrends
        drifts = np.linspace(-0.0008, 0.0014, 48)
        for i, d in enumerate(drifts):
            rets = rng.normal(d, 0.006, size=n)
            prices[f"PEER_{i:02d}"] = 50.0 * np.cumprod(1.0 + rets)

        # Steady leader: consistent strong gains across all lookbacks
        steady_rets = np.full(n, 0.0024)
        prices["STEADY_LEADER"] = 50.0 * np.cumprod(1.0 + steady_rets)

        # Extreme past outlier that rallied +600% over first ~315 days, then crashed ~-42% over last 25 days
        crash_rets = np.full(n, 0.0062)
        crash_rets[-25:] = -0.022  # ~-42.6% drawdown over last ~5 weeks
        prices["CRASH_OUTLIER"] = 50.0 * np.cumprod(1.0 + crash_rets)

        panel = pd.DataFrame(prices, index=dates)
        rs_panels = self.mod.compute_rank_of_ranks_panels(panel)

        steady_info = self.mod.extract_rs_snapshot_and_trajectory("STEADY_LEADER", rs_panels)
        crash_info = self.mod.extract_rs_snapshot_and_trajectory("CRASH_OUTLIER", rs_panels)

        # Verify CRASH_OUTLIER still had massive 12M return (> +200%), yet Rank-of-Ranks penalizes it sharply!
        crash_12m_ret = (panel["CRASH_OUTLIER"].iloc[-1] / panel["CRASH_OUTLIER"].iloc[-253]) - 1.0
        steady_12m_ret = (panel["STEADY_LEADER"].iloc[-1] / panel["STEADY_LEADER"].iloc[-253]) - 1.0
        self.assertGreater(crash_12m_ret, steady_12m_ret)

        # Pillar 3: Steady leader outranks crashing outlier in Rank-of-Ranks RS_12M and RS_3M
        self.assertGreater(steady_info["rs_rating"], crash_info["rs_rating"])
        self.assertGreaterEqual(steady_info["rs_rating"], 95)
        self.assertLess(crash_info["rs_rating"], 80)
        self.assertLess(crash_info["rs_3m"], 15)

        # Pillar 4: Rolling trajectory catches the step-down from former 99 leader!
        self.assertGreaterEqual(crash_info["rs_1m_ago"], 95)
        self.assertGreater(crash_info["rs_1m_ago"], crash_info["rs_2w_ago"])
        self.assertGreater(crash_info["rs_2w_ago"], crash_info["rs_1w_ago"])
        self.assertGreater(crash_info["rs_1w_ago"], crash_info["rs_rating"])
        self.assertEqual(crash_info["rs_trend"], "Step-Down Warning")


if __name__ == "__main__":
    unittest.main()
