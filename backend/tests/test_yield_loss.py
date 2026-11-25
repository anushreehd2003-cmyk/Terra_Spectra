"""Unit tests for the Agronomic Crop Yield Loss Modeling & Carbon Abatement Engine."""

import sys
import unittest

sys.path.insert(0, "backend")

from app.pipeline.yield_loss_engine import (
    CropYieldParameters,
    AgronomicYieldAndCarbonEngine,
)
from app.api.endpoints import get_yield_and_carbon_roi


class TestYieldLossAndCarbonEngine(unittest.TestCase):
    def setUp(self):
        self.engine = AgronomicYieldAndCarbonEngine()

    def test_crop_profiles_integrity(self):
        profiles = CropYieldParameters.CROP_PROFILES
        self.assertEqual(len(profiles), 4)
        total_acres = sum(p["acres"] for p in profiles.values())
        self.assertEqual(total_acres, 1000.0)

        for p in profiles.values():
            self.assertGreater(p["baseline_yield_bu_per_acre"], 0.0)
            self.assertGreater(p["market_price_usd_per_bu"], 0.0)
            # Unchecked loss must be higher than mitigated early VRA loss
            self.assertGreater(p["unchecked_yield_loss_pct"], p["mitigated_yield_loss_pct"])

    def test_yield_and_esg_computation(self):
        res = self.engine.compute_yield_and_esg_impact(
            targeted_liters_used=200.0,
            blanket_liters_baseline=1000.0,
        )

        self.assertIn("summary", res)
        self.assertIn("carbon_and_esg_abatement", res)
        self.assertIn("zone_breakdown", res)

        summary = res["summary"]
        self.assertGreater(summary["total_harvest_revenue_protected_usd"], 20000.0)
        self.assertGreater(summary["total_crop_yield_saved_bushels"], 5000.0)
        self.assertGreater(summary["total_crop_yield_saved_metric_tons"], 100.0)

        esg = res["carbon_and_esg_abatement"]
        self.assertAlmostEqual(esg["chemical_liters_saved"], 800.0, delta=1.0)
        self.assertGreater(esg["total_ghg_abated_metric_tons_co2e"], 5.0)
        self.assertGreater(esg["carbon_offset_credit_value_usd"], 50.0)
        self.assertGreater(esg["active_ingredient_avoided_kg"], 100.0)

    def test_custom_commodity_pricing(self):
        custom_prices = {"Winter Wheat": 10.00, "Corn / Maize": 7.00}
        custom_engine = AgronomicYieldAndCarbonEngine(custom_prices=custom_prices)
        res = custom_engine.compute_yield_and_esg_impact()

        wheat_zone = next(z for z in res["zone_breakdown"] if z["crop"] == "Winter Wheat")
        self.assertEqual(wheat_zone["market_price_usd_per_bu"], 10.00)

    def test_api_yield_carbon_endpoint(self):
        resp = get_yield_and_carbon_roi(wheat_price=7.50, corn_price=5.20)
        self.assertEqual(resp.get("status"), "success")
        self.assertIn("summary", resp)
        self.assertIn("carbon_and_esg_abatement", resp)
        self.assertIn("zone_breakdown", resp)
        self.assertEqual(len(resp["zone_breakdown"]), 4)


if __name__ == "__main__":
    unittest.main()

