import unittest

from external_breadth import (
    format_external_breadth_line,
    parse_breadth_sliders_payload,
    parse_market_breadth_payload,
)


class TestExternalBreadth(unittest.TestCase):
    def test_parse_market_breadth_payload(self):
        payload = {
            "last_updated": "2026-12-24T19:12:34+00:00",
            "data": [
                {
                    "date": "2026-12-17",
                    "pct_above_10d": 38.8,
                    "pct_above_50d": 29.6,
                    "pct_above_100d": 26.7,
                    "pct_above_200d": 30.2,
                    "spx_pct_above_50d": 34.7,
                    "spx_pct_above_200d": 47.7,
                    "ndx_pct_above_50d": 37.6,
                    "ndx_pct_above_200d": 44.4,
                    "r2k_pct_above_50d": 29.4,
                    "r2k_pct_above_200d": 30.3,
                    "nasdaq_pct_above_50d": 31.8,
                    "nasdaq_pct_above_200d": 28.8,
                },
                *[{} for _ in range(4)],
                {
                    "date": "2026-12-24",
                    "market_stocks": 4336,
                    "pct_above_10d": 71.47,
                    "pct_above_50d": 37.73,
                    "pct_above_100d": 31.85,
                    "pct_above_200d": 33.33,
                    "spx_members": 502,
                    "spx_pct_above_10d": 91.04,
                    "spx_pct_above_50d": 52.39,
                    "spx_pct_above_100d": 56.37,
                    "spx_pct_above_200d": 58.12,
                    "ndx_members": 101,
                    "ndx_pct_above_50d": 48.51,
                    "ndx_pct_above_200d": 52.53,
                    "r2k_members": 1975,
                    "r2k_pct_above_50d": 36.71,
                    "r2k_pct_above_200d": 32.56,
                    "nasdaq_stocks": 2448,
                    "nasdaq_pct_above_50d": 34.97,
                    "nasdaq_pct_above_200d": 29.91,
                },
            ],
        }
        parsed = parse_market_breadth_payload(payload)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["as_of"], "2026-12-24")
        all_us = parsed["all_us"]
        self.assertEqual(all_us["pct_above_50d"], 37.7)
        self.assertEqual(all_us["pct_above_200d"], 33.3)
        self.assertEqual(all_us["chg_5d_50d"], 8.1)
        self.assertEqual(all_us["chg_5d_200d"], 3.1)
        self.assertEqual(all_us["ratio_50_200"], 1.13)
        self.assertEqual(all_us["tone"], "WEAK")
        self.assertEqual(len(parsed["universes"]), 5)

    def test_parse_breadth_sliders_payload(self):
        payload = {
            "generated_at": "2026-12-24T19:30:50+00:00",
            "universes": {
                "all": {
                    "as_of": "2026-12-24",
                    "n_counted": 14,
                    "cumulative": {"5y": 57.7, "10y": 55.2, "all": 54.9},
                    "cumulative_five_ago": {"5y": 51.7, "10y": 50.6, "all": 50.5},
                    "indicators": [
                        {
                            "key": "osc",
                            "name": "McClellan Oscillator",
                            "display": "+52",
                            "value": 52.1,
                            "windows": {"5y": {"pct": 92.5}},
                        },
                        {
                            "key": "bpi",
                            "name": "Bullish Percent Index",
                            "display": "43.4%",
                            "value": 43.4,
                            "windows": {"5y": {"pct": 32.7}},
                        },
                    ],
                },
                "spx": {
                    "n_counted": 14,
                    "cumulative": {"5y": 60.5},
                    "cumulative_five_ago": {"5y": 54.0},
                },
            },
        }
        parsed = parse_breadth_sliders_payload(payload)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["all_us"]["pct_5y"], 57.7)
        self.assertEqual(parsed["all_us"]["chg_5d"], 6.0)
        self.assertEqual(parsed["all_us"]["tone"], "MIDDLING")
        self.assertEqual(len(parsed["sub_indicators"]), 2)
        self.assertEqual(parsed["sub_indicators"][0]["key"], "osc")

        line = format_external_breadth_line({"as_of": "2026-12-24", "market_breadth": parsed})
        self.assertIn("thetrading.tools (2026-12-24)", line)
        self.assertIn("57.7th pct", line)


if __name__ == "__main__":
    unittest.main()
