"""Unit tests for the Canopy Microclimate Simulator and Spore Germination Risk Engine."""

import sys
import unittest
import numpy as np

sys.path.insert(0, "backend")

from app.pipeline.microclimate_engine import (
    CanopyMicroclimateSimulator,
    SporeGerminationModel,
    MicroclimateRiskFusionEngine,
)
from app.api.endpoints import get_microclimate_risk_simulation


class TestCanopyMicroclimateEngine(unittest.TestCase):
    def setUp(self):
        self.simulator = CanopyMicroclimateSimulator(seed=42)
        self.model = SporeGerminationModel()

    def test_saturation_vapor_pressure_tetens(self):
        # At 20C, e_s is approximately 2.34 kPa
        es_20 = self.simulator.compute_saturation_vapor_pressure(20.0)
        self.assertAlmostEqual(es_20, 2.338, delta=0.05)

        # Monotonically increasing with temperature
        es_10 = self.simulator.compute_saturation_vapor_pressure(10.0)
        es_30 = self.simulator.compute_saturation_vapor_pressure(30.0)
        self.assertLess(es_10, es_20)
        self.assertLess(es_20, es_30)

    def test_vapor_pressure_deficit(self):
        # 100% RH => VPD should be 0.0 kPa
        vpd_saturated = self.simulator.compute_vapor_pressure_deficit(20.0, 100.0)
        self.assertAlmostEqual(vpd_saturated, 0.0, delta=1e-3)

        # 50% RH => VPD should be half of saturation vapor pressure
        vpd_half = self.simulator.compute_vapor_pressure_deficit(20.0, 50.0)
        self.assertAlmostEqual(vpd_half, 2.338 / 2.0, delta=0.05)

    def test_simulate_hourly_weather_dimensions(self):
        days = 3
        timeline = self.simulator.simulate_hourly_weather(total_days=days)
        self.assertEqual(len(timeline), days * 24)

        for rec in timeline:
            self.assertIn("temperature_c", rec)
            self.assertIn("relative_humidity_pct", rec)
            self.assertIn("vapor_pressure_deficit_kpa", rec)
            self.assertIn("leaf_wetness_active", rec)
            self.assertIn("wind_speed_kmh", rec)
            self.assertIn("precipitation_prob_pct", rec)
            # Reasonable biological boundaries
            self.assertGreaterEqual(rec["relative_humidity_pct"], 30.0)
            self.assertLessEqual(rec["relative_humidity_pct"], 100.0)

    def test_spore_germination_temperature_efficiency(self):
        # Below T_min (4C) => 0
        self.assertEqual(self.model.temperature_efficiency(2.0), 0.0)
        # Above T_max (29C) => 0
        self.assertEqual(self.model.temperature_efficiency(32.0), 0.0)
        # At optimal (17.5C) => close to 1.0
        opt_eff = self.model.temperature_efficiency(17.5)
        self.assertAlmostEqual(opt_eff, 1.0, delta=0.05)

    def test_daily_germination_index_aggregation(self):
        timeline = self.simulator.simulate_hourly_weather(total_days=4)
        summary = self.model.compute_daily_germination_index(timeline)

        self.assertIn("mean_germination_risk", summary)
        self.assertIn("peak_germination_risk", summary)
        self.assertIn("alert_level", summary)
        self.assertIn("agronomic_advice", summary)
        self.assertGreaterEqual(summary["mean_germination_risk"], 0.0)
        self.assertLessEqual(summary["mean_germination_risk"], 1.0)

    def test_spray_window_and_risk_fusion(self):
        timeline = self.simulator.simulate_hourly_weather(total_days=2)
        spray = MicroclimateRiskFusionEngine.evaluate_spray_window(timeline)

        self.assertIn("spray_suitability", spray)
        self.assertIn("favorable_spray_hours", spray)
        self.assertIn("favorable_window_pct", spray)

        zones_spec = {
            "Zone A (Corn)": 0.08,
            "Zone B (Wheat Focus)": 0.82,
            "Zone C (Soybeans)": 0.04,
            "Zone D (Barley)": 0.65,
        }
        fused = MicroclimateRiskFusionEngine.compute_zone_fused_risk(zones_spec, macro_germination_risk=0.72)
        self.assertEqual(len(fused), 4)
        for z in fused:
            self.assertIn("fused_disease_risk", z)
            # Fused risk should be elevated relative to raw spectral when microclimate is high
            self.assertGreaterEqual(z["fused_disease_risk"], z["hyperspectral_spectral_risk"])

    def test_api_microclimate_endpoint(self):
        res = get_microclimate_risk_simulation(days=3)
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("days_simulated"), 3)
        self.assertIn("canopy_telemetry_now", res)
        self.assertIn("spore_germination", res)
        self.assertIn("spray_advisory", res)
        self.assertIn("zone_fused_risk", res)
        self.assertEqual(len(res["zone_fused_risk"]), 4)


if __name__ == "__main__":
    unittest.main()

