"""Unit tests for the 5-pillar DRIVE improvements & 4-pillar Rank-of-Ranks RS Rating."""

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


class TestDriveFivePillarImprovements(unittest.TestCase):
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
        near_12m = sum(w for lb, w in weights["12m"] if lb <= 63)
        far_12m = sum(w for lb, w in weights["12m"] if lb > 63)
        self.assertAlmostEqual(near_12m, 0.50, places=6)
        self.assertAlmostEqual(far_12m, 0.50, places=6)

    def test_pillar3_and_pillar4_outlier_resistance_and_stepdown(self):
        rng = np.random.default_rng(7)
        dates = pd.bdate_range(end="2026-12-24", periods=340)
        n = len(dates)

        prices = {}
        drifts = np.linspace(-0.0008, 0.0014, 48)
        for i, d in enumerate(drifts):
            rets = rng.normal(d, 0.006, size=n)
            prices[f"PEER_{i:02d}"] = 50.0 * np.cumprod(1.0 + rets)

        prices["STEADY_LEADER"] = 50.0 * np.cumprod(1.0 + np.full(n, 0.0024))

        crash_rets = np.full(n, 0.0062)
        crash_rets[-25:] = -0.022
        prices["CRASH_OUTLIER"] = 50.0 * np.cumprod(1.0 + crash_rets)

        panel = pd.DataFrame(prices, index=dates)
        rs_panels = self.mod.compute_rank_of_ranks_panels(panel)

        steady_info = self.mod.extract_rs_snapshot_and_trajectory("STEADY_LEADER", rs_panels)
        crash_info = self.mod.extract_rs_snapshot_and_trajectory("CRASH_OUTLIER", rs_panels)

        self.assertGreater(steady_info["rs_rating"], crash_info["rs_rating"])
        self.assertGreaterEqual(steady_info["rs_rating"], 95)
        self.assertLess(crash_info["rs_rating"], 80)
        self.assertLess(crash_info["rs_3m"], 15)
        self.assertGreaterEqual(crash_info["rs_1m_ago"], 95)
        self.assertGreater(crash_info["rs_1m_ago"], crash_info["rs_2w_ago"])
        self.assertGreater(crash_info["rs_2w_ago"], crash_info["rs_1w_ago"])
        self.assertGreater(crash_info["rs_1w_ago"], crash_info["rs_rating"])
        self.assertEqual(crash_info["rs_trend"], "Step-Down Warning")

    def test_d_distribution_day_five_percent_expiration_and_power_trend(self):
        dates = pd.bdate_range(end="2026-12-24", periods=80)
        close = np.linspace(100.0, 110.0, 80)
        vol = np.full(80, 10_000_000.0)
        # Inject a distribution day 15 sessions ago, then rally +8% above it so it MUST expire
        close[-16] = 104.0
        close[-15] = 103.0  # -0.96% drop
        vol[-15] = 14_000_000.0  # higher volume
        close[-14:] = np.linspace(105.0, 115.0, 14)  # > 103 * 1.05 = 108.15 -> expires!
        df = pd.DataFrame(
            {
                "Open": close * 0.998,
                "High": close * 1.005,
                "Low": close * 0.995,
                "Close": close,
                "Volume": vol,
            },
            index=dates,
        )
        res = self.mod.evaluate_market_timing(df, benchmark="SPY")
        self.assertEqual(res.distribution_days_1m, 0)
        self.assertGreaterEqual(res.expired_dist_days, 1)
        self.assertTrue(res.power_trend)
        self.assertTrue(res.buy_window_open)

    def test_v_pocket_pivot_vcp_and_atr_extension(self):
        dates = pd.bdate_range(end="2026-12-24", periods=280)
        bench_close = np.linspace(500.0, 520.0, 280)
        bench_df = pd.DataFrame(
            {"Close": bench_close, "High": bench_close * 1.005, "Low": bench_close * 0.995, "Volume": np.full(280, 5e7)},
            index=dates,
        )

        # Construct a clean Stage 2 stock with tight VCP consolidation and a Pocket Pivot on the final bar
        close = np.linspace(50.0, 100.0, 280)
        # Tight 10-day shelf around 99.5-100.5 with volume dry-up
        close[-11:-1] = np.array([100.0, 99.6, 100.2, 99.8, 100.1, 99.7, 100.0, 99.9, 100.1, 99.8])
        close[-1] = 101.2  # up day launching off 10MA (~99.9), <= 1.05 * 10MA
        high = close * 1.008
        low = close * 0.992
        high[:-15] = close[:-15] * 1.035  # wider ATR inside 50d window so ATR(10) < ATR(50)
        low[:-15] = close[:-15] * 0.965
        vol = np.full(280, 1_000_000.0)
        vol[-10:-1] = 500_000.0  # VDU: 10d avg vol < 0.80 * 50d avg vol
        vol[-1] = 900_000.0  # exceeds max down-day volume (500k) in prior 10 sessions -> Pocket Pivot!

        stock_df = pd.DataFrame({"High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)
        tech = self.mod.analyze_stock_technicals("TEST_PP", stock_df, bench_df)
        self.assertTrue(tech["uptrend_template_pass"])
        self.assertTrue(tech["vcp_tight"])
        self.assertTrue(tech["pocket_pivot"])
        self.assertFalse(tech["is_extended"])

        # Parabolic extension check: spike +40% in final 3 days -> must trigger is_extended=True
        ext_close = close.copy()
        ext_close[-3:] = [115.0, 128.0, 142.0]
        ext_df = pd.DataFrame(
            {"High": ext_close * 1.01, "Low": ext_close * 0.99, "Close": ext_close, "Volume": vol},
            index=dates,
        )
        ext_tech = self.mod.analyze_stock_technicals("TEST_EXT", ext_df, bench_df)
        self.assertTrue(ext_tech["is_extended"])
        self.assertGreater(ext_tech["ext_from_50ma_atr"], 5.0)

    def test_e_base_effect_guardrail_and_turnaround(self):
        # Negative prior-year EPS turning positive should flag turnaround instead of +3400% YoY distortion
        turnaround_series = [
            ("2025-03-31", -0.10),
            ("2025-06-30", -0.08),
            ("2025-09-30", -0.05),
            ("2025-12-31", -0.02),
            ("2026-03-31", 0.01),
            ("2026-06-30", 0.05),
            ("2026-09-30", 0.12),
            ("2026-12-31", 0.40),
        ]
        _, yoy, is_turn, skipped = self.mod.compute_yoy_growth_series_guarded(
            turnaround_series, max_quarters=4, min_positive_base=0.05
        )
        self.assertEqual(yoy, [])
        self.assertTrue(is_turn)
        self.assertTrue(skipped)

        # Clean positive base >= $0.05 computes exact YoY %
        clean_series = [
            ("2025-03-31", 0.50),
            ("2025-06-30", 0.60),
            ("2025-09-30", 0.70),
            ("2025-12-31", 0.80),
            ("2026-03-31", 0.75),
            ("2026-06-30", 0.96),
            ("2026-09-30", 1.19),
            ("2026-12-31", 1.44),
        ]
        _, yoy_clean, is_turn_clean, _ = self.mod.compute_yoy_growth_series_guarded(
            clean_series, max_quarters=4, min_positive_base=0.05
        )
        self.assertFalse(is_turn_clean)
        self.assertEqual(yoy_clean, [50.0, 60.0, 70.0, 80.0])

    def test_i_msci_gics_taxonomy_and_resolution(self):
        # Verify official MSCI GICS 2023+ structural counts
        self.assertEqual(len(self.mod.GICS_SECTORS), 11)
        self.assertEqual(len(self.mod.GICS_INDUSTRY_GROUPS), 25)
        self.assertEqual(len(self.mod.GICS_SUB_INDUSTRIES), 163)

        map_gics = self.mod.map_text_to_gics

        # Exact official GICS 2023+ reclassifications
        pay = map_gics("Financials", "Transaction & Payment Processing Services")
        self.assertEqual(pay.sector, "Financials")
        self.assertEqual(pay.industry_group, "Financial Services")
        self.assertEqual(pay.sub_industry_code, "40201060")

        dpo = map_gics("Industrials", "Data Processing & Outsourced Services")
        self.assertEqual(dpo.sector, "Industrials")
        self.assertEqual(dpo.industry_group, "Commercial & Professional Services")
        self.assertEqual(dpo.sub_industry_code, "20202030")

        dc_reit = map_gics("Real Estate", "Data Center REITs")
        self.assertEqual(dc_reit.sector, "Real Estate")
        self.assertEqual(dc_reit.industry_group, "Equity Real Estate Investment Trusts (REITs)")
        self.assertEqual(dc_reit.sub_industry_code, "60108050")

        # Yahoo / NASDAQ crosswalk into official MSCI GICS
        sw = map_gics("Technology", "Software - Infrastructure")
        self.assertEqual(sw.sector, "Information Technology")
        self.assertEqual(sw.industry_group, "Software & Services")
        self.assertEqual(sw.sub_industry, "Systems Software")
        self.assertEqual(sw.sub_industry_code, "45103020")

        semi = map_gics("Technology", "Semiconductors")
        self.assertEqual(semi.sector, "Information Technology")
        self.assertEqual(semi.industry_group, "Semiconductors & Semiconductor Equipment")
        self.assertEqual(semi.sub_industry_code, "45301020")

        bio = map_gics("Healthcare", "Biotechnology")
        self.assertEqual(bio.sector, "Health Care")
        self.assertEqual(bio.industry_group, "Pharmaceuticals, Biotechnology & Life Sciences")
        self.assertEqual(bio.sub_industry_code, "35201010")

        ship = map_gics("Industrials", "Marine Shipping")
        self.assertEqual(ship.sector, "Industrials")
        self.assertEqual(ship.industry_group, "Transportation")
        self.assertEqual(ship.sub_industry, "Marine Transportation")
        self.assertEqual(ship.sub_industry_code, "20303010")


if __name__ == "__main__":
    unittest.main()
