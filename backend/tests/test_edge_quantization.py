"""Unit tests for the Edge Inference Optimization & Dynamic INT8 Quantization Profiler."""

import sys
import unittest

sys.path.insert(0, "backend")

from app.models.spectral_vit import Hybrid3DCNNViT
from app.models.edge_quantization import EdgeQuantizationProfiler
from app.api.endpoints import get_edge_quantization_profile


class TestEdgeQuantizationProfiler(unittest.TestCase):
    def setUp(self):
        self.model = Hybrid3DCNNViT(
            in_spectral_channels=30,
            num_classes=3,
            embed_dim=64,
            depth=2,
            num_heads=4,
        )
        self.profiler = EdgeQuantizationProfiler(self.model)

    def test_fp32_vs_int8_compression_and_fidelity(self):
        report = self.profiler.run_profile(
            sample_shape=(1, 1, 30, 16, 16),
            target_device="jetson_orin_nano",
        )
        self.assertIn("fp32_baseline", report)
        self.assertIn("int8_quantized", report)
        self.assertIn("optimization_gains", report)

        fp32_mb = report["fp32_baseline"]["model_size_mb"]
        int8_mb = report["int8_quantized"]["model_size_mb"]
        self.assertLess(int8_mb, fp32_mb)
        self.assertGreater(report["optimization_gains"]["size_compression_pct"], 20.0)
        self.assertGreater(report["optimization_gains"]["cosine_fidelity_pct"], 95.0)
        self.assertTrue(report["target_hardware"]["edge_memory_compliant"])

    def test_uav_arm_edge_profile(self):
        report = self.profiler.run_profile(
            sample_shape=(1, 1, 30, 16, 16),
            target_device="uav_arm_edge",
        )
        self.assertEqual(report["target_hardware"]["profile_id"], "uav_arm_edge")
        self.assertEqual(report["target_hardware"]["power_envelope_w"], 10)
        self.assertGreater(report["int8_quantized"]["throughput_acres_per_sec"], 100.0)

    def test_api_edge_quantization_endpoint(self):
        resp = get_edge_quantization_profile(target_device="jetson_orin_nano")
        self.assertEqual(resp.get("status"), "success")
        self.assertIn("optimization_gains", resp)
        self.assertIn("target_hardware", resp)


if __name__ == "__main__":
    unittest.main()

