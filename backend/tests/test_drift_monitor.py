"""Unit tests for the Spectral Covariate Drift & Model Confidence Monitor."""

import sys
import unittest
import numpy as np

sys.path.insert(0, "backend")

from app.utils.cube_simulator import HyperspectralCubeSimulator
from app.pipeline.drift_monitor import SpectralDriftMonitor
from app.api.endpoints import get_model_drift_monitor


class TestSpectralDriftMonitor(unittest.TestCase):
    def setUp(self):
        sim = HyperspectralCubeSimulator(height=32, width=32, seed=42)
        self.scene = sim.generate_scene(infection_foci_count=2)
        self.ref_cube = self.scene["cube"]
        self.risk_map = self.scene["risk_map"]
        self.monitor = SpectralDriftMonitor()

    def test_zero_drift_is_stable(self):
        cur_cube = self.monitor.simulate_production_drift(self.ref_cube, drift_severity=0.0)
        report = self.monitor.evaluate_drift(self.ref_cube, cur_cube, risk_map=self.risk_map)
        self.assertLess(report["overall_psi"], 0.05)
        self.assertEqual(report["health_status"], "STABLE")
        self.assertEqual(len(report["regional_drift"]), 7)

    def test_high_drift_triggers_retraining_alert(self):
        cur_cube = self.monitor.simulate_production_drift(self.ref_cube, drift_severity=0.60)
        report = self.monitor.evaluate_drift(self.ref_cube, cur_cube, risk_map=self.risk_map)
        self.assertGreaterEqual(report["max_regional_psi"], 0.25)
        self.assertIn(
            report["health_status"],
            ["MODERATE_DRIFT_WATCH", "CRITICAL_RETRAINING_REQUIRED"],
        )

    def test_prediction_entropy_bounds(self):
        entropy = self.monitor.compute_prediction_entropy(self.risk_map)
        self.assertGreaterEqual(entropy["mean_shannon_entropy"], 0.0)
        self.assertLessEqual(entropy["max_shannon_entropy"], 0.70)

    def test_api_drift_monitor_endpoint(self):
        resp = get_model_drift_monitor(drift_severity=0.20)
        self.assertEqual(resp.get("status"), "success")
        self.assertIn("overall_psi", resp)
        self.assertIn("health_status", resp)
        self.assertIn("regional_drift", resp)
        self.assertIn("pca_latent_centroid_shift", resp)


if __name__ == "__main__":
    unittest.main()

