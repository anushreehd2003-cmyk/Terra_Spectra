"""Canopy Microclimate Simulator & Fungal Spore Germination Risk Engine.

Models micrometeorological dynamics within the crop canopy (temperature, relative humidity,
vapor pressure deficit, and leaf wetness duration) to simulate fungal pathogen germination
kinetics (e.g. Puccinia striiformis / Zymoseptoria tritici) and fuse weather-derived risk
with subvisual hyperspectral reflectance anomalies.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from app.core.config import settings


class CanopyMicroclimateSimulator:
    """Simulates realistic hourly canopy microclimate dynamics over a multi-day window."""

    def __init__(self, seed: Optional[int] = 42):
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def compute_saturation_vapor_pressure(temp_c: float) -> float:
        """Compute saturation vapor pressure (e_s) in kPa using the Tetens equation."""
        return float(0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3)))

    @classmethod
    def compute_vapor_pressure_deficit(cls, temp_c: float, relative_humidity: float) -> float:
        """Compute canopy Vapor Pressure Deficit (VPD) in kPa.

        VPD < 0.3 kPa indicates near-saturated conditions favorable for dew and fungal hyphae growth.
        VPD > 1.5 kPa indicates high evaporative stress inhibiting spore survival.
        """
        es = cls.compute_saturation_vapor_pressure(temp_c)
        ea = es * (max(0.0, min(100.0, relative_humidity)) / 100.0)
        return float(max(0.0, es - ea))

    def simulate_hourly_weather(self, total_days: int = 7) -> List[Dict[str, Any]]:
        """Simulate realistic diurnal microclimate cycles across the requested number of days."""
        total_hours = total_days * 24
        timeline = []

        base_temp = 16.5  # Mean temp in Celsius
        temp_amplitude = 6.0  # Diurnal swing (+/- 6C)
        base_rh = 76.0  # Mean Relative Humidity (%)

        for h in range(total_hours):
            day_idx = h // 24
            hour_of_day = h % 24

            # Diurnal solar cycle: minimum temp at 05:00, peak at 14:00
            diurnal_phase = (hour_of_day - 5.0) / 24.0 * 2.0 * np.pi
            temp = base_temp + temp_amplitude * np.sin(diurnal_phase - np.pi / 2.0)
            temp += float(self.rng.normal(0, 0.4))

            # Inverse humidity cycle: highest at dawn (92-98%), lowest at peak heat (50-65%)
            rh = base_rh - 22.0 * np.sin(diurnal_phase - np.pi / 2.0)
            # Add overnight dew spikes
            if hour_of_day in [2, 3, 4, 5, 6]:
                rh += float(self.rng.uniform(8.0, 16.0))
            else:
                rh += float(self.rng.normal(0, 1.5))
            rh = float(np.clip(rh, 35.0, 99.5))

            # Leaf Wetness Duration (LWD) boolean check:
            # Active when RH >= 88% or early morning condensation occurs
            is_wet = bool(rh >= 88.0 or (hour_of_day in [4, 5, 6] and rh >= 82.0))

            vpd = self.compute_vapor_pressure_deficit(temp, rh)

            # Wind speed: higher in afternoon, calm at night
            wind_speed_kmh = float(np.clip(8.0 + 5.0 * np.sin(diurnal_phase) + self.rng.normal(0, 1.8), 2.0, 28.0))

            # Precipitation probability (%)
            rain_prob = float(np.clip((rh - 70.0) * 1.5 if rh > 70.0 else 2.0, 0.0, 90.0))

            timeline.append({
                "hour_index": h,
                "day": day_idx + 1,
                "hour_of_day": hour_of_day,
                "temperature_c": round(temp, 1),
                "relative_humidity_pct": round(rh, 1),
                "vapor_pressure_deficit_kpa": round(vpd, 3),
                "leaf_wetness_active": is_wet,
                "wind_speed_kmh": round(wind_speed_kmh, 1),
                "precipitation_prob_pct": round(rain_prob, 1),
            })

        return timeline


class SporeGerminationModel:
    """Nonlinear biophysical model of fungal spore germination (Puccinia / Zymoseptoria)."""

    def __init__(
        self,
        t_min: float = 4.0,
        t_opt: float = 17.5,
        t_max: float = 29.0,
        critical_wet_hours: float = 6.0,
    ):
        self.t_min = t_min
        self.t_opt = t_opt
        self.t_max = t_max
        self.critical_wet_hours = critical_wet_hours

    def temperature_efficiency(self, temp_c: float) -> float:
        """Cardina-type beta thermal function for fungal spore germination efficiency in [0, 1]."""
        if temp_c <= self.t_min or temp_c >= self.t_max:
            return 0.0

        num = (temp_c - self.t_min) * ((self.t_max - temp_c) ** ((self.t_max - self.t_opt) / (self.t_opt - self.t_min)))
        den = (self.t_opt - self.t_min) * ((self.t_max - self.t_opt) ** ((self.t_max - self.t_opt) / (self.t_opt - self.t_min)))
        val = num / (den + 1e-9)
        return float(np.clip(val, 0.0, 1.0))

    def compute_daily_germination_index(self, hourly_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute fungal spore germination risk index across an hourly timeline."""
        consecutive_wet_hours = 0
        total_wet_hours = 0
        hourly_risk_series = []

        for rec in hourly_records:
            temp = rec["temperature_c"]
            is_wet = rec["leaf_wetness_active"]
            vpd = rec["vapor_pressure_deficit_kpa"]

            if is_wet:
                consecutive_wet_hours += 1
                total_wet_hours += 1
            else:
                consecutive_wet_hours = max(0, consecutive_wet_hours - 2)

            # Thermal growth rate
            t_eff = self.temperature_efficiency(temp)

            # Moisture factor: ramps up when consecutive wet hours meet critical threshold
            moisture_factor = float(np.clip(consecutive_wet_hours / self.critical_wet_hours, 0.0, 1.0))

            # Low VPD bonus (high humidity supports hyphal extension)
            vpd_factor = 1.0 if vpd < 0.4 else float(np.clip(1.0 - (vpd - 0.4) / 1.0, 0.1, 1.0))

            hourly_risk = float(np.clip(t_eff * moisture_factor * vpd_factor, 0.0, 1.0))
            hourly_risk_series.append(round(hourly_risk, 3))

        mean_risk = float(np.mean(hourly_risk_series)) if hourly_risk_series else 0.0
        peak_risk = float(np.max(hourly_risk_series)) if hourly_risk_series else 0.0

        if mean_risk >= 0.65 or peak_risk >= 0.85:
            alert_level = "CRITICAL_INFECTION_CONDITIONS"
            advice = "High spore germination pressure. Immediate pre-symptomatic VRA fungicide application recommended."
        elif mean_risk >= 0.35 or peak_risk >= 0.55:
            alert_level = "ELEVATED_RISK"
            advice = "Moderate spore pressure. Continuous canopy monitoring and targeted perimeter buffer application suggested."
        else:
            alert_level = "FAVORABLE_LOW_RISK"
            advice = "Low atmospheric pathogen pressure. Normal preventive scout schedule."

        return {
            "mean_germination_risk": round(mean_risk, 3),
            "peak_germination_risk": round(peak_risk, 3),
            "total_leaf_wetness_hours": total_wet_hours,
            "alert_level": alert_level,
            "agronomic_advice": advice,
            "sample_hourly_risk": hourly_risk_series[::max(1, len(hourly_risk_series) // 24)],
        }


class MicroclimateRiskFusionEngine:
    """Fuses physical hyperspectral anomalies with meteorological spore germination pressure."""

    @classmethod
    def evaluate_spray_window(cls, hourly_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Assess spray operational weather windows (wind drift vs rain wash-off vs evaporation)."""
        favorable_hours = 0
        marginal_hours = 0
        unfavorable_hours = 0

        for r in hourly_records:
            wind = r["wind_speed_kmh"]
            rain_prob = r["precipitation_prob_pct"]
            vpd = r["vapor_pressure_deficit_kpa"]

            if wind > 18.0 or rain_prob > 35.0:
                unfavorable_hours += 1
            elif wind >= 12.0 or vpd > 1.6 or rain_prob > 15.0:
                marginal_hours += 1
            else:
                favorable_hours += 1

        total = max(1, favorable_hours + marginal_hours + unfavorable_hours)
        favorable_pct = round((favorable_hours / total) * 100.0, 1)

        status = "EXCELLENT" if favorable_pct >= 55.0 else ("MODERATE" if favorable_pct >= 30.0 else "POOR")

        return {
            "spray_suitability": status,
            "favorable_spray_hours": favorable_hours,
            "favorable_window_pct": favorable_pct,
            "wind_drift_risk": "High (>18 km/h)" if unfavorable_hours > 20 else "Controlled (<14 km/h)",
            "rain_washoff_risk_pct": round(float(np.mean([r["precipitation_prob_pct"] for r in hourly_records])), 1),
            "recommended_application_window": "06:00 - 10:30 AM (Low wind, moderate humidity)",
        }

    @classmethod
    def compute_zone_fused_risk(
        cls,
        zones_hyperspectral_risk: Dict[str, float],
        macro_germination_risk: float,
    ) -> List[Dict[str, Any]]:
        """Fuse spatial spectral anomaly score with microclimate germination coefficient."""
        results = []
        for zone_id, spec_risk in zones_hyperspectral_risk.items():
            # Bayesian-inspired risk fusion:
            # Fused = 1 - (1 - S_spec) * (1 - 0.7 * M_clim)
            fused_risk = 1.0 - (1.0 - spec_risk) * (1.0 - 0.7 * macro_germination_risk)
            fused_risk = float(np.clip(fused_risk, 0.0, 1.0))

            if fused_risk >= 0.70:
                priority = "P1_URGENT_TREATMENT"
            elif fused_risk >= 0.40:
                priority = "P2_TARGETED_VRA_BUFFER"
            else:
                priority = "P3_MONITOR_HEALTHY"

            results.append({
                "zone_id": zone_id,
                "hyperspectral_spectral_risk": round(spec_risk, 3),
                "microclimate_spore_risk": round(macro_germination_risk, 3),
                "fused_disease_risk": round(fused_risk, 3),
                "treatment_priority": priority,
            })

        return results

