"""Geospatial Data Pipeline Package (Rasterio, PCA, Tiling, Ingestion, Georeferencing, Temporal, GeoTIFF)."""

from app.pipeline.spectral_reduction import SpectralDimensionalityReducer
from app.pipeline.ingestion import HyperspectralIngestionPipeline
from app.pipeline.georeference import AffineGeoTransform, GeoreferencedHeatmapBuilder
from app.pipeline.tiling_engine import GaussianTileStitcher
from app.pipeline.temporal_progression import TemporalProgressionEngine
from app.pipeline.geotiff_exporter import PrescriptionMapGenerator, GeoTIFFExporter
from app.pipeline.disease_spread import FungalSpreadCA, EnvironmentalConditions
from app.pipeline.microclimate_engine import (
    CanopyMicroclimateSimulator,
    SporeGerminationModel,
    MicroclimateRiskFusionEngine,
)
from app.pipeline.yield_loss_engine import (
    CropYieldParameters,
    AgronomicYieldAndCarbonEngine,
)
from app.pipeline.cloud_masking import (
    CloudAndShadowMasker,
    CrossSensorHarmonizer,
)
from app.pipeline.drone_mission_planner import DroneMissionPlanner
from app.pipeline.drift_monitor import SpectralDriftMonitor
from app.pipeline.phenology_indices import HyperspectralIndexCalculator

__all__ = [
    "SpectralDimensionalityReducer",
    "HyperspectralIngestionPipeline",
    "AffineGeoTransform",
    "GeoreferencedHeatmapBuilder",
    "GaussianTileStitcher",
    "TemporalProgressionEngine",
    "PrescriptionMapGenerator",
    "GeoTIFFExporter",
    "FungalSpreadCA",
    "EnvironmentalConditions",
    "CanopyMicroclimateSimulator",
    "SporeGerminationModel",
    "MicroclimateRiskFusionEngine",
    "CropYieldParameters",
    "AgronomicYieldAndCarbonEngine",
    "CloudAndShadowMasker",
    "CrossSensorHarmonizer",
    "DroneMissionPlanner",
    "SpectralDriftMonitor",
    "HyperspectralIndexCalculator",
]
