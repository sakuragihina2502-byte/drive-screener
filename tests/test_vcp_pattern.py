import unittest

from vcp_pattern import (
    _adjust_alternating_extrema,
    _count_tightening_contractions,
    _measure_contractions,
    detect_classic_vcp,
)


class TestMarcoHuiVcpPattern(unittest.TestCase):
    def test_contraction_counting_logic(self):
        # Newest -> oldest: 5.0%, 11.5%, 24.0%, then 18.0% (stops because 18 < 24)
        pairs = [
            {"depth_pct": 5.0},
            {"depth_pct": 11.5},
            {"depth_pct": 24.0},
            {"depth_pct": 18.0},
        ]
        self.assertEqual(_count_tightening_contractions(pairs), 3)

        # Single wide contraction stops at 1
        self.assertEqual(_count_tightening_contractions([{"depth_pct": 12.0}, {"depth_pct": 8.0}]), 1)

    def test_alternating_extrema_and_measure(self):
        # Build synthetic series with clear local peaks/troughs spaced > 10 bars apart
        def ramp(a, b, steps):
            return [a + (b - a) * (i / (steps - 1)) for i in range(steps)]

        closes = (
            ramp(70, 100, 14)       # peak ~100 at idx 13
            + ramp(99, 76, 13)      # trough ~76 (-24%) at idx 26
            + ramp(77, 98, 13)      # peak ~98 at idx 39
            + ramp(97, 87, 13)      # trough ~87 (-11.2%) at idx 52
            + ramp(88, 97, 13)      # peak ~97 at idx 65
            + ramp(96, 92, 13)      # trough ~92 (-5.2%) at idx 78
            + ramp(92.5, 95.5, 11)  # consolidating below 97 pivot
        )
        highs = [c + 0.3 for c in closes]
        lows = [c - 0.3 for c in closes]

        adj_h, adj_l = _adjust_alternating_extrema(highs, lows, order=10)
        self.assertGreaterEqual(len(adj_h), 3)
        self.assertGreaterEqual(len(adj_l), 3)

        pairs = _measure_contractions(highs, lows, adj_h, adj_l)
        num_c = _count_tightening_contractions(pairs)
        self.assertEqual(num_c, 3)
        self.assertGreater(pairs[2]["depth_pct"], pairs[1]["depth_pct"])
        self.assertGreater(pairs[1]["depth_pct"], pairs[0]["depth_pct"])

    def test_detect_classic_vcp_dataframe(self):
        try:
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("pandas not installed locally (runs in GitHub Actions)")
            return

        def ramp(a, b, steps):
            return [a + (b - a) * (i / (steps - 1)) for i in range(steps)]

        closes = (
            ramp(70, 100, 14)
            + ramp(99, 76, 13)
            + ramp(77, 98, 13)
            + ramp(97, 87, 13)
            + ramp(88, 97, 13)
            + ramp(96, 92, 13)
            + ramp(92.5, 95.5, 11)
        )
        vols = [1_200_000] * (len(closes) - 5) + [450_000] * 5  # 5d < 30d avg volume
        idx = pd.date_range("2026-08-01", periods=len(closes), freq="B")
        df = pd.DataFrame(
            {
                "Open": closes,
                "High": [c + 0.3 for c in closes],
                "Low": [c - 0.3 for c in closes],
                "Close": closes,
                "Volume": vols,
            },
            index=idx,
        )
        res = detect_classic_vcp(df)
        self.assertTrue(res["vcp_classic_pass"], msg=f"Unexpected VCP result: {res}")
        self.assertEqual(res["vcp_t_count"], 3)
        self.assertTrue(res["vcp_vol_contracting"])
        self.assertIsNotNone(res["vcp_pivot"])
        self.assertLess(res["vcp_dist_pivot_pct"], 0)
        self.assertEqual(res["vcp_chart"]["method"], "marco-hui-order10")


if __name__ == "__main__":
    unittest.main()
