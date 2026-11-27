"""Unit tests for Atmospheric Cloud/Shadow QA Masking & Sentinel-2 Cross-Sensor Harmonization."""

import sys
import unittest
import numpy as np

sys.path.insert(0, "backend")

from app.utils.cube_simulator import HyperspectralCubeSimulator
from app.pipeline.cloud_masking import CloudAndShadowMasker, CrossSensorHarmonizer
from app.api.endpoints import get_cloud_mask_and_harmonization_qa


class TestCloudMaskingAndHarmonization(unittest.TestCase):
    def setUp(self):
        sim = HyperspectralCubeSimulator(height=32, width=32, seed=42)
        self.scene = sim.generate_scene(infection_foci_count=2)
        self.cube = self.scene["cube"]
        self.masker = CloudAndShadowMasker()
        self.harmonizer = CrossSensorHarmonizer()

    def test_cloud_and_shadow_injection_and_detection(self):
        contaminated, gt_mask = self.masker.inject_synthetic_clouds(
            self.cube, cloud_fraction=0.15, seed=42
        )
        # Ensure clouds/cirrus/shadows were injected
        self.assertGreater(np.sum(gt_mask > 0), 10)

        detected_qa = self.masker.detect_qa_mask(contaminated)
        self.assertEqual(detected_qa.shape, (32, 32))

        # Check high overlap with opaque clouds & shadows
        cloud_recall = np.sum((detected_qa == self.masker.QA_OPAQUE_CLOUD) & (gt_mask == self.masker.QA_OPAQUE_CLOUD))
        self.assertGreater(cloud_recall, 0)

    def test_spectral_inpainting_restores_quality(self):
        contaminated, _ = self.masker.inject_synthetic_clouds(
            self.cube, cloud_fraction=0.12, seed=7
        )
        qa_mask = self.masker.detect_qa_mask(contaminated)
        cleaned, info = self.masker.inpaint_contaminated_pixels(contaminated, qa_mask)

        self.assertEqual(cleaned.shape, self.cube.shape)
        self.assertGreater(info["pixels_inpainted"], 0)

        # Error vs clean cube should decrease substantially after inpainting
        mse_before = float(np.mean((self.cube - contaminated) ** 2))
        mse_after = float(np.mean((self.cube - cleaned) ** 2))
        self.assertLess(mse_after, mse_before)

    def test_sentinel2_harmonization_srf(self):
        s2_bands = self.harmonizer.synthesize_sentinel2_cube(self.cube)
        self.assertEqual(len(s2_bands), 9)
        for name, arr in s2_bands.items():
            self.assertEqual(arr.shape, (32, 32))
            self.assertGreaterEqual(float(np.min(arr)), 0.0)
            self.assertLessEqual(float(np.max(arr)), 1.0)

        indices = self.harmonizer.compute_harmonized_indices(self.cube)
        self.assertIn("mean_s2_ndvi", indices)
        self.assertIn("mean_s2_ndre", indices)
        self.assertIn("mean_s2_ci_red_edge", indices)
        self.assertGreater(indices["mean_s2_ndvi"], 0.2)

    def test_api_cloud_mask_qa_endpoint(self):
        resp = get_cloud_mask_and_harmonization_qa(cloud_cover_fraction=0.15)
        self.assertEqual(resp.get("status"), "success")
        self.assertIn("qa_summary", resp)
        self.assertIn("inpainting_metrics", resp)
        self.assertIn("sentinel2_harmonization", resp)
        self.assertIn("qa_grid_sample", resp)


if __name__ == "__main__":
    unittest.main()

