"""Unit tests for the Narrow-Band Hyperspectral Biophysical Indices & Phenology Engine."""

import sys
import unittest
import numpy as np

sys.path.insert(0, "backend")

from app.utils.cube_simulator import HyperspectralCubeSimulator
from app.pipeline.phenology_indices import HyperspectralIndexCalculator
from app.api.endpoints import get_biophysical_indices


class TestBiophysicalIndices(unittest.TestCase):
    def setUp(self):
        sim = HyperspectralCubeSimulator(height=32, width=32, seed=42)
        self.scene = sim.generate_scene(infection_foci_count=3)
        self.calc = HyperspectralIndexCalculator()

    def test_index_maps_shapes_and_finiteness(self):
        maps = self.calc.compute_index_maps(self.scene["cube"])
        self.assertEqual(set(maps.keys()), {"NDRE", "NDWI", "PRI", "PSRI", "ARI1"})
        for name, arr in maps.items():
            self.assertEqual(arr.shape, (32, 32))
            self.assertTrue(np.all(np.isfinite(arr)), f"{name} contains non-finite values")

    def test_pre_symptomatic_separability_and_phenology(self):
        report = self.calc.analyze_scene(
            cube=self.scene["cube"],
            disease_mask=self.scene["disease_mask"],
        )
        self.assertEqual(len(report["indices"]), 5)
        self.assertEqual(len(report["zone_phenology"]), 4)

        ndre_entry = next(i for i in report["indices"] if i["index"] == "NDRE")
        self.assertGreater(ndre_entry["pre_symptomatic_cohens_d"], 0.4)

        total_acres = sum(z["acres"] for z in report["zone_phenology"])
        self.assertAlmostEqual(total_acres, 1000.0, delta=0.5)

    def test_api_biophysical_indices_endpoint(self):
        resp = get_biophysical_indices()
        self.assertEqual(resp.get("status"), "success")
        self.assertIn("indices", resp)
        self.assertIn("zone_phenology", resp)
        self.assertEqual(len(resp["indices"]), 5)


if __name__ == "__main__":
    unittest.main()
