"""Autonomous UAV / Drone Flight Path & MAVLink Mission Planner.

Translates TerraSpectra's 2D pre-symptomatic disease risk maps into optimized
Boustrophedon (lawnmower) drone spray/scouting waypoint trajectories, computing
battery swap cycles, payload tank refills, and exporting QGroundControl / MAVLink
compatible JSON flight plans.
"""

import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from app.core.config import settings
from app.pipeline.georeference import AffineGeoTransform


class DroneMissionPlanner:
    """Generates targeted UAV flight trajectories over pre-symptomatic disease hotspots."""

    BATTERY_ENDURANCE_MIN = 18.0   # Typical agricultural drone flight time per LiPo pack
    TANK_CAPACITY_LITERS = 40.0    # DJI Agras T40 / enterprise sprayer tank capacity
    EARTH_RADIUS_M = 6371000.0

    def __init__(self, transform: Optional[AffineGeoTransform] = None):
        self.transform = transform or AffineGeoTransform()

    @classmethod
    def haversine_distance_m(cls, lon1: float, lat1: float, lon2: float, lat2: float) -> float:
        """Compute great-circle distance in meters between two WGS84 coordinates."""
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlam = math.radians(lon2 - lon1)
        a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
        return float(2.0 * cls.EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1.0 - a)))

    def generate_mission_plan(
        self,
        risk_map: np.ndarray,
        risk_threshold: float = 0.40,
        altitude_m: float = 12.0,
        swath_width_m: float = 8.0,
        speed_ms: float = 7.5,
    ) -> Dict[str, Any]:
        """Generate a Boustrophedon waypoint trajectory over hotspot pixels."""
        H, W = risk_map.shape
        hotspot_mask = risk_map >= risk_threshold
        hotspot_pixels = int(np.sum(hotspot_mask))
        total_pixels = H * W
        acres_per_pixel = settings.FARM_TOTAL_ACRES / total_pixels
        hotspot_acres = round(float(hotspot_pixels * acres_per_pixel), 2)

        # Build Boustrophedon (zig-zag row-by-row) sweep across rows containing hotspots
        waypoints: List[Dict[str, Any]] = []
        pixel_path: List[List[int]] = []

        # Home / Launch point at South-West corner of farm
        home_lon, home_lat = self.transform.pixel_to_geo(H - 1, 0)
        waypoints.append({
            "seq": 0,
            "action": "TAKEOFF_HOME",
            "lat": home_lat,
            "lon": home_lon,
            "alt_m": round(altitude_m, 1),
            "speed_ms": round(speed_ms, 1),
            "spray_active": False,
            "spray_rate_l_ha": 0.0,
            "pixel": [H - 1, 0],
        })

        seq = 1
        for r in range(H):
            cols = np.where(hotspot_mask[r])[0]
            if len(cols) == 0:
                continue

            # Alternate sweep direction on odd rows for optimal Boustrophedon pathing
            ordered_cols = cols if (r % 2 == 0) else cols[::-1]

            # Add entry and exit waypoints for contiguous segments along this row
            start_col = int(ordered_cols[0])
            end_col = int(ordered_cols[-1])

            for col_idx in ([start_col] if start_col == end_col else [start_col, end_col]):
                lon, lat = self.transform.pixel_to_geo(r, col_idx)
                local_risk = float(risk_map[r, col_idx])
                spray_rate = 3.5 if local_risk >= 0.80 else 2.5
                waypoints.append({
                    "seq": seq,
                    "action": "SPRAY_WAYPOINT",
                    "lat": lat,
                    "lon": lon,
                    "alt_m": round(altitude_m, 1),
                    "speed_ms": round(speed_ms, 1),
                    "spray_active": True,
                    "spray_rate_l_ha": spray_rate,
                    "pixel": [int(r), int(col_idx)],
                })
                pixel_path.append([int(r), int(col_idx)])
                seq += 1

        # Return to Launch (RTL)
        waypoints.append({
            "seq": seq,
            "action": "RETURN_TO_LAUNCH",
            "lat": home_lat,
            "lon": home_lon,
            "alt_m": round(altitude_m, 1),
            "speed_ms": round(speed_ms, 1),
            "spray_active": False,
            "spray_rate_l_ha": 0.0,
            "pixel": [H - 1, 0],
        })

        # Compute total flight path distance
        total_distance_m = 0.0
        for i in range(1, len(waypoints)):
            total_distance_m += self.haversine_distance_m(
                waypoints[i - 1]["lon"],
                waypoints[i - 1]["lat"],
                waypoints[i]["lon"],
                waypoints[i]["lat"],
            )

        total_distance_km = total_distance_m / 1000.0
        # Add 15% overhead for waypoint turns and acceleration
        flight_time_min = (total_distance_m / max(1.0, speed_ms)) / 60.0 * 1.15
        battery_packs_needed = max(1, math.ceil(flight_time_min / self.BATTERY_ENDURANCE_MIN))

        # Blanket full-farm 1,000-acre flight baseline for comparison
        farm_area_m2 = settings.FARM_TOTAL_ACRES * 4046.86
        blanket_distance_m = farm_area_m2 / max(1.0, swath_width_m)
        blanket_time_min = (blanket_distance_m / max(1.0, speed_ms)) / 60.0 * 1.15
        flight_time_saved_pct = max(
            0.0, (1.0 - (flight_time_min / max(1.0, blanket_time_min))) * 100.0
        )

        # Estimate chemical volume needed for hotspots
        hotspot_ha = hotspot_acres * 0.404686
        estimated_liters = hotspot_ha * 2.65
        tank_refills = max(1, math.ceil(estimated_liters / self.TANK_CAPACITY_LITERS))

        return {
            "mission_protocol": "MAVLink v2 / QGroundControl JSON",
            "aircraft_profile": "Autonomous Heavy-Lift Agricultural UAV (40L Payload)",
            "flight_parameters": {
                "altitude_agl_m": round(altitude_m, 1),
                "swath_width_m": round(swath_width_m, 1),
                "cruise_speed_ms": round(speed_ms, 1),
                "risk_threshold": risk_threshold,
            },
            "logistics": {
                "target_hotspot_acres": hotspot_acres,
                "total_waypoints": len(waypoints),
                "total_distance_km": round(total_distance_km, 2),
                "estimated_flight_time_min": round(flight_time_min, 1),
                "blanket_farm_flight_time_min": round(blanket_time_min, 1),
                "flight_time_saved_pct": round(flight_time_saved_pct, 1),
                "battery_packs_required": battery_packs_needed,
                "estimated_payload_liters": round(estimated_liters, 1),
                "tank_refill_cycles": tank_refills,
            },
            "pixel_path": pixel_path,
            "waypoints": waypoints,
        }

