"""Agronomic Crop Yield Loss Modeling & Carbon Abatement Engine.

Quantifies the agricultural and environmental return on investment (ROI) of TerraSpectra's
3-week pre-symptomatic disease forecasting. Models zone-specific crop yield penalties
under unchecked fungal infection vs. early VRA mitigation, harvest revenue protected,
and Scope 1 (tractor diesel) and Scope 3 (chemical manufacturing) carbon footprint abatement.
"""

from typing import Dict, Any, List, Optional
import numpy as np

from app.core.config import settings


class CropYieldParameters:
    """Standard agronomic yield baselines and market pricing for Midwest row crops."""

    CROP_PROFILES = {
        "plot-nw": {
            "zone_name": "Zone A: North-West Corn",
            "crop": "Corn / Maize",
            "acres": 250.0,
            "baseline_yield_bu_per_acre": 185.0,  # Bushels / acre
            "bushel_weight_kg": 25.4,             # Standard 56 lb / bu
            "market_price_usd_per_bu": 4.85,      # USD / bushel
            "unchecked_yield_loss_pct": 38.0,     # Late-detected blight damage
            "mitigated_yield_loss_pct": 4.5,      # Early VRA bio-fungicide damage
        },
        "plot-ne": {
            "zone_name": "Zone B: North-East Wheat (Infection Focus)",
            "crop": "Winter Wheat",
            "acres": 250.0,
            "baseline_yield_bu_per_acre": 76.0,
            "bushel_weight_kg": 27.2,             # Standard 60 lb / bu
            "market_price_usd_per_bu": 6.75,
            "unchecked_yield_loss_pct": 58.0,     # Heavy stripe rust / septoria
            "mitigated_yield_loss_pct": 6.2,
        },
        "plot-sw": {
            "zone_name": "Zone C: South-West Soybeans",
            "crop": "Soybeans",
            "acres": 250.0,
            "baseline_yield_bu_per_acre": 54.0,
            "bushel_weight_kg": 27.2,             # Standard 60 lb / bu
            "market_price_usd_per_bu": 12.40,
            "unchecked_yield_loss_pct": 28.0,     # Low baseline risk zone
            "mitigated_yield_loss_pct": 3.0,
        },
        "plot-se": {
            "zone_name": "Zone D: South-East Barley (Secondary Focus)",
            "crop": "Barley",
            "acres": 250.0,
            "baseline_yield_bu_per_acre": 82.0,
            "bushel_weight_kg": 21.8,             # Standard 48 lb / bu
            "market_price_usd_per_bu": 5.20,
            "unchecked_yield_loss_pct": 46.0,     # Secondary fungal hotspot
            "mitigated_yield_loss_pct": 5.0,
        },
    }

    # ESG Emission Factors
    DIESEL_L_PER_HA_SPRAYED = 3.4          # Tractor diesel consumed per hectare sprayed
    DIESEL_EMISSION_KG_CO2_PER_L = 2.68    # EPA GHG emission factor for diesel
    CHEMICAL_EMISSION_KG_CO2_PER_L = 14.8  # Cradle-to-gate lifecycle emissions of synthetic fungicide
    ACTIVE_INGREDIENT_KG_PER_L = 0.25      # Typical fungicide concentration (250 g/L)
    CARBON_OFFSET_PRICE_USD_PER_MT = 25.0  # Voluntary carbon market price per metric ton CO2e


class AgronomicYieldAndCarbonEngine:
    """Calculates protected harvest yield, financial gain, and ESG carbon abatement."""

    def __init__(
        self,
        custom_prices: Optional[Dict[str, float]] = None,
        carbon_credit_price: float = CropYieldParameters.CARBON_OFFSET_PRICE_USD_PER_MT,
    ):
        self.custom_prices = custom_prices or {}
        self.carbon_credit_price = carbon_credit_price

    def compute_yield_and_esg_impact(
        self,
        risk_map: Optional[np.ndarray] = None,
        targeted_liters_used: float = 216.0,
        blanket_liters_baseline: float = 1011.7,
    ) -> Dict[str, Any]:
        """Compute full agronomic yield and environmental abatement report."""
        zone_reports = []
        total_baseline_revenue = 0.0
        total_unchecked_revenue = 0.0
        total_protected_revenue = 0.0
        total_bushels_saved = 0.0
        total_metric_tons_saved = 0.0

        for zone_id, profile in CropYieldParameters.CROP_PROFILES.items():
            acres = profile["acres"]
            base_bu_acre = profile["baseline_yield_bu_per_acre"]
            crop_name = profile["crop"]
            price_bu = self.custom_prices.get(crop_name, profile["market_price_usd_per_bu"])
            kg_per_bu = profile["bushel_weight_kg"]

            # Potential harvest under 100% healthy conditions
            total_potential_bu = acres * base_bu_acre
            base_rev = total_potential_bu * price_bu
            total_baseline_revenue += base_rev

            # Unchecked infection scenario (no early warning)
            uncheck_loss_bu = total_potential_bu * (profile["unchecked_yield_loss_pct"] / 100.0)
            uncheck_harvest_bu = total_potential_bu - uncheck_loss_bu
            uncheck_rev = uncheck_harvest_bu * price_bu
            total_unchecked_revenue += uncheck_rev

            # TerraSpectra early-warning VRA scenario
            mitigated_loss_bu = total_potential_bu * (profile["mitigated_yield_loss_pct"] / 100.0)
            mitigated_harvest_bu = total_potential_bu - mitigated_loss_bu
            mitigated_rev = mitigated_harvest_bu * price_bu
            total_protected_revenue += mitigated_rev

            # Net yield saved by early 3-week warning
            bu_saved = uncheck_loss_bu - mitigated_loss_bu
            metric_tons_saved = (bu_saved * kg_per_bu) / 1000.0
            rev_saved = bu_saved * price_bu

            total_bushels_saved += bu_saved
            total_metric_tons_saved += metric_tons_saved

            zone_reports.append({
                "zone_id": zone_id,
                "zone_name": profile["zone_name"],
                "crop": crop_name,
                "acres": acres,
                "market_price_usd_per_bu": round(price_bu, 2),
                "potential_yield_bushels": round(total_potential_bu, 1),
                "unchecked_loss_bushels": round(uncheck_loss_bu, 1),
                "unchecked_harvest_value_usd": round(uncheck_rev, 2),
                "terraspectra_harvest_value_usd": round(mitigated_rev, 2),
                "net_harvest_revenue_saved_usd": round(rev_saved, 2),
                "yield_saved_bushels": round(bu_saved, 1),
                "yield_saved_metric_tons": round(metric_tons_saved, 2),
                "yield_protection_efficiency_pct": round(
                    ((uncheck_loss_bu - mitigated_loss_bu) / max(1.0, uncheck_loss_bu)) * 100.0, 1
                ),
            })

        net_harvest_benefit_usd = max(0.0, total_protected_revenue - total_unchecked_revenue)

        # -------------------------------------------------------------
        # Environmental, Chemical & Carbon Footprint Abatement (ESG)
        # -------------------------------------------------------------
        liters_saved = max(0.0, blanket_liters_baseline - targeted_liters_used)
        hectares_total = settings.FARM_TOTAL_ACRES * 0.404686

        # Fraction of total farm acreage that skipped spraying
        fraction_skipped = liters_saved / max(1e-3, blanket_liters_baseline)
        ha_skipped = hectares_total * fraction_skipped

        # 1. Scope 1: Diesel reduction from eliminated tractor spray passes
        diesel_saved_liters = ha_skipped * CropYieldParameters.DIESEL_L_PER_HA_SPRAYED
        co2_diesel_avoided_kg = diesel_saved_liters * CropYieldParameters.DIESEL_EMISSION_KG_CO2_PER_L

        # 2. Scope 3: Embodied chemical manufacturing emissions avoided
        co2_chemical_avoided_kg = liters_saved * CropYieldParameters.CHEMICAL_EMISSION_KG_CO2_PER_L

        # Total GHG avoided in metric tons CO2e
        total_co2e_avoided_kg = co2_diesel_avoided_kg + co2_chemical_avoided_kg
        total_co2e_avoided_mt = total_co2e_avoided_kg / 1000.0

        # Carbon offset value
        carbon_credit_value_usd = total_co2e_avoided_mt * self.carbon_credit_price

        # Active ingredient chemical leaching avoided (preventing soil/aquatic run-off)
        active_ingredient_avoided_kg = liters_saved * CropYieldParameters.ACTIVE_INGREDIENT_KG_PER_L

        return {
            "farm_name": settings.FARM_NAME,
            "total_acres": settings.FARM_TOTAL_ACRES,
            "summary": {
                "total_harvest_revenue_protected_usd": round(net_harvest_benefit_usd, 2),
                "total_crop_yield_saved_bushels": round(total_bushels_saved, 1),
                "total_crop_yield_saved_metric_tons": round(total_metric_tons_saved, 2),
                "overall_yield_preservation_ratio_pct": round(
                    (total_protected_revenue / max(1.0, total_baseline_revenue)) * 100.0, 1
                ),
            },
            "carbon_and_esg_abatement": {
                "chemical_liters_saved": round(liters_saved, 1),
                "active_ingredient_avoided_kg": round(active_ingredient_avoided_kg, 2),
                "tractor_diesel_saved_liters": round(diesel_saved_liters, 1),
                "ghg_diesel_avoided_kg_co2": round(co2_diesel_avoided_kg, 1),
                "ghg_chemical_avoided_kg_co2": round(co2_chemical_avoided_kg, 1),
                "total_ghg_abated_metric_tons_co2e": round(total_co2e_avoided_mt, 3),
                "carbon_offset_credit_value_usd": round(carbon_credit_value_usd, 2),
                "esg_sustainability_rating": "AAA (High Carbon & Chemical Abatement)",
            },
            "zone_breakdown": zone_reports,
        }

