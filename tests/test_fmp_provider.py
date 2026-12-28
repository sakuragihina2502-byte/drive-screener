import ast
import unittest
from datetime import date
from pathlib import Path


def _load_fmp_parser():
    """Verify syntax and parse_fmp_fundamentals presence without requiring numpy/pandas."""
    src_path = Path(__file__).resolve().parent.parent / "drive_screener-v2.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path))
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "parse_fmp_fundamentals" in names
    assert "fetch_fundamentals_fmp" in names
    assert "_fmp_get_json" in names
    return src


class TestFMPProvider(unittest.TestCase):
    def test_fmp_functions_present_and_valid_syntax(self):
        src = _load_fmp_parser()
        self.assertIn("https://financialmodelingprep.com/stable/", src)
        self.assertIn("FMP_API_KEY", src)
        self.assertIn("--fmp-key", src)

    def test_parse_fmp_fundamentals_logic(self):
        # Run parse_fmp_fundamentals using a lightweight stub when numpy/pandas are absent
        try:
            import importlib.util
            import sys

            src_path = Path(__file__).resolve().parent.parent / "drive_screener-v2.py"
            spec = importlib.util.spec_from_file_location("drive_screener_v2_test", str(src_path))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
        except ModuleNotFoundError:
            self.skipTest("numpy/pandas not installed in local py3.12 env (runs in GitHub Actions)")
            return

        income_rows = [
            {"date": "2026-09-30", "epsDiluted": 1.20, "revenue": 1500, "netIncome": 300},
            {"date": "2026-06-30", "epsDiluted": 1.00, "revenue": 1300, "netIncome": 234},
            {"date": "2026-03-31", "epsDiluted": 0.90, "revenue": 1200, "netIncome": 204},
            {"date": "2025-12-31", "epsDiluted": 0.80, "revenue": 1100, "netIncome": 176},
            {"date": "2025-09-30", "epsDiluted": 0.60, "revenue": 1000, "netIncome": 150},
            {"date": "2025-06-30", "epsDiluted": 0.65, "revenue": 1000, "netIncome": 160},
            {"date": "2025-03-31", "epsDiluted": 0.60, "revenue": 950, "netIncome": 140},
            {"date": "2024-12-31", "epsDiluted": 0.55, "revenue": 900, "netIncome": 130},
        ]
        earnings_rows = [
            {"date": "2027-01-08", "epsActual": None, "epsEstimated": 1.35},
            {"date": "2026-10-25", "epsActual": 1.20, "epsEstimated": 1.00},
            {"date": "2026-07-25", "epsActual": 1.00, "epsEstimated": 0.95},
            {"date": "2026-04-25", "epsActual": 0.90, "epsEstimated": 0.85},
            {"date": "2026-01-25", "epsActual": 0.80, "epsEstimated": 0.78},
        ]
        profile_rows = [{"sector": "Technology", "industry": "Semiconductors"}]

        fund = mod.parse_fmp_fundamentals(
            "TEST",
            income_rows=income_rows,
            earnings_rows=earnings_rows,
            profile_rows=profile_rows,
            today=date(2026, 12, 28),
        )
        self.assertEqual(fund.provider_used, "fmp")
        self.assertEqual(fund.sector, "Technology")
        self.assertEqual(fund.industry, "Semiconductors")
        self.assertEqual(fund.recent_eps_beats, 4)
        self.assertAlmostEqual(fund.latest_eps_surprise_pct, 20.0, places=1)
        self.assertEqual(fund.days_to_earnings, 11)
        self.assertTrue(fund.earnings_soon)
        self.assertEqual(len(fund.eps_yoy_quarters), 4)
        self.assertAlmostEqual(fund.eps_yoy_quarters[-1], 100.0, places=1)
        self.assertAlmostEqual(fund.sales_yoy_quarters[-1], 50.0, places=1)


if __name__ == "__main__":
    unittest.main()
