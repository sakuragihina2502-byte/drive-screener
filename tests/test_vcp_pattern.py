import unittest

from vcp_pattern import _extract_zigzag_swings, _is_decreasing_series, detect_classic_vcp


class TestVcpPattern(unittest.TestCase):
    def test_zigzag_and_decreasing_helper(self):
        # Construct a clean 3-contraction series: peak 100 -> 78 (-22%) -> 99 -> 88 (-11.1%) -> 99 -> 94 (-5%)
        prices = (
            [80, 85, 90, 95, 100]
            + [95, 88, 82, 78]
            + [84, 90, 96, 99]
            + [95, 91, 88]
            + [92, 96, 99]
            + [97, 94, 96, 98]
        )
        highs = [p + 0.5 for p in prices]
        lows = [p - 0.5 for p in prices]
        swings = _extract_zigzag_swings(highs, lows, reversal_pct=0.04)
        self.assertGreaterEqual(len(swings), 4)
        self.assertTrue(_is_decreasing_series([22.0, 11.1, 5.0]))
        self.assertFalse(_is_decreasing_series([10.0, 15.0, 20.0]))
        self.assertFalse(_is_decreasing_series([25.0, 20.0, 18.0]))

    def test_detect_classic_vcp_dataframe(self):
        try:
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("pandas not installed locally (runs in GitHub Actions)")
            return

        # Pre-base uptrend + 3 tightening contractions with shrinking volume
        pre = [70 + i * 1.5 for i in range(20)]  # reaches 98.5
        t1 = [100, 94, 87, 81, 76, 80, 86, 92, 99]          # -24%
        t2 = [99, 95, 90, 88, 91, 95, 98.5]                 # -11%
        t3 = [98.5, 96.5, 94.0, 95.5, 97.5, 98.0]           # -4.6%
        closes = pre + t1 + t2 + t3
        vols = (
            [1_000_000] * len(pre)
            + [1_200_000] * len(t1)
            + [850_000] * len(t2)
            + [450_000] * len(t3)
        )
        idx = pd.date_range("2026-10-01", periods=len(closes), freq="B")
        df = pd.DataFrame(
            {
                "Open": closes,
                "High": [c * 1.005 for c in closes],
                "Low": [c * 0.995 for c in closes],
                "Close": closes,
                "Volume": vols,
            },
            index=idx,
        )
        res = detect_classic_vcp(df)
        self.assertTrue(res["vcp_classic_pass"], msg=f"Unexpected VCP result: {res}")
        self.assertGreaterEqual(res["vcp_t_count"], 2)
        self.assertTrue(res["vcp_vol_contracting"])
        self.assertIsNotNone(res["vcp_pivot"])
        self.assertIsNotNone(res["vcp_stop_ref"])
        self.assertIsNotNone(res["vcp_chart"])
        self.assertGreater(len(res["vcp_chart"]["waves"]), 0)


if __name__ == "__main__":
    unittest.main()
