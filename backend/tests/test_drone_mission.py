"""Unit tests for the Autonomous UAV Flight Path & MAVLink Mission Planner."""

import sys
import unittest
import numpy as np

sys.path.insert(0, "backend")

from app.pipeline.drone_mission_planner import DroneMissionPlanner
from app.pipeline.georeference import AffineGeoTransform
from app.api.endpoints import export_drone_mission_plan


class TestDroneMissionPlanner(unittest.TestCase):
    def setUp(self):
        self.transform = AffineGeoTransform()
        self.planner = DroneMissionPlanner(transform=self.transform)

    def test_haversine_distance(self):
        # Distance between identical points is 0
        self.assertAlmostEqual(
            self.planner.haversine_distance_m(-93.09, 41.87, -93.09, 41.87), 0.0, delta=1e-3
        )
        # 0.01 deg latitude is ~1,111 meters
        d = self.planner.haversine_distance_m(-93.09, 41.87, -93.09, 41.88)
        self.assertAlmostEqual(d, 1111.9, delta=25.0)

    def test_boustrophedon_waypoint_generation(self):
        risk_map = np.zeros((32, 32), dtype=np.float32)
        risk_map[5:10, 8:15] = 0.72
        risk_map[18:22, 20:26] = 0.88

        mission = self.planner.generate_mission_plan(
            risk_map=risk_map,
            risk_threshold=0.40,
            altitude_m=12.0,
            swath_width_m=8.0,
            speed_ms=7.5,
        )

        self.assertIn("logistics", mission)
        self.assertIn("waypoints", mission)
        self.assertIn("pixel_path", mission)

        waypoints = mission["waypoints"]
        self.assertGreater(len(waypoints), 4)
        self.assertEqual(waypoints[0]["action"], "TAKEOFF_HOME")
        self.assertEqual(waypoints[-1]["action"], "RETURN_TO_LAUNCH")

        # All waypoints must fall inside farm WGS84 bounds
        for wp in waypoints:
            self.assertTrue(
                self.transform.validate_coordinate_containment(wp["lon"], wp["lat"])
            )

        # Targeted UAV flight should save significant time over blanket 1000-acre sweep
        self.assertGreater(mission["logistics"]["flight_time_saved_pct"], 50.0)
        self.assertGreaterEqual(mission["logistics"]["battery_packs_required"], 1)

    def test_api_drone_mission_endpoint(self):
        resp = export_drone_mission_plan(altitude_m=15.0, swath_width_m=10.0, speed_ms=8.0)
        self.assertEqual(resp.get("status"), "success")
        self.assertEqual(resp["flight_parameters"]["altitude_agl_m"], 15.0)
        self.assertIn("waypoints", resp)
        self.assertIn("hotspot_grid", resp)
        self.assertGreater(len(resp["waypoints"]), 2)


if __name__ == "__main__":
    unittest.main()

