"""Atmospheric Cloud/Shadow QA Masking, Spectral Inpainting & Sentinel-2 Harmonization.

Detects opaque clouds, thin cirrus (1380 nm water-vapor band), and cast cloud shadows
in 204-band hyperspectral cubes to prevent false-positive disease alarms. Performs
spatial-spectral inpainting over contaminated pixels and harmonizes hyperspectral bands
to Sentinel-2 MSI Spectral Response Functions (SRF) for cross-mission validation.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np

from app.core.config import settings
from app.utils.spectral_physics import generate_wavelength_grid


class CloudAndShadowMasker:
    """Pixel-level Quality Assurance (QA) masker and spatial-spectral gap-filler."""

    # QA Class IDs
    QA_CLEAR = 0
    QA_THIN_CIRRUS = 1
    QA_OPAQUE_CLOUD = 2
    QA_CLOUD_SHADOW = 3

    def __init__(self, num_bands: int = settings.NUM_SPECTRAL_BANDS):
        self.wavelengths = generate_wavelength_grid(num_bands=num_bands)
        self.blue_idx = int(np.argmin(np.abs(self.wavelengths - 470.0)))
        self.green_idx = int(np.argmin(np.abs(self.wavelengths - 550.0)))
        self.red_idx = int(np.argmin(np.abs(self.wavelengths - 665.0)))
        self.nir_idx = int(np.argmin(np.abs(self.wavelengths - 850.0)))
        self.cirrus_idx = int(np.argmin(np.abs(self.wavelengths - 1380.0)))
        self.swir_idx = int(np.argmin(np.abs(self.wavelengths - 1610.0)))

    def inject_synthetic_clouds(
        self,
        cube: np.ndarray,
        cloud_fraction: float = 0.12,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inject realistic opaque clouds, cirrus wisps, and cast shadows for QA testing."""
        rng = np.random.default_rng(seed)
        C, H, W = cube.shape
        contaminated = cube.copy()
        gt_mask = np.zeros((H, W), dtype=np.uint8)

        if cloud_fraction <= 0.0:
            return contaminated, gt_mask

        # Place circular/elliptical cloud blobs proportional to cloud_fraction
        num_clouds = max(1, int(round(cloud_fraction * 25)))
        for _ in range(num_clouds):
            cy = int(rng.integers(3, max(4, H - 3)))
            cx = int(rng.integers(3, max(4, W - 3)))
            radius = float(rng.uniform(1.8, 3.8))

            y_grid, x_grid = np.ogrid[:H, :W]
            dist = np.sqrt((y_grid - cy) ** 2 + (x_grid - cx) ** 2)

            # Opaque cloud core
            cloud_core = dist <= radius * 0.7
            # Thin cirrus halo
            cirrus_halo = (dist > radius * 0.7) & (dist <= radius)

            # Cast shadow shifted south-east (+2, +2)
            dist_shadow = np.sqrt((y_grid - (cy + 2)) ** 2 + (x_grid - (cx + 2)) ** 2)
            shadow_zone = (dist_shadow <= radius * 0.75) & (~cloud_core) & (~cirrus_halo)

            # Apply physical spectral signatures:
            # 1. Opaque cloud: high flat reflectance across all bands (0.75 - 0.92)
            contaminated[:, cloud_core] = rng.uniform(0.78, 0.92)
            gt_mask[cloud_core] = self.QA_OPAQUE_CLOUD

            # 2. Thin cirrus: elevated blue + strong 1380nm cirrus band spike
            contaminated[:, cirrus_halo] = contaminated[:, cirrus_halo] * 0.7 + 0.18
            contaminated[self.cirrus_idx - 2 : self.cirrus_idx + 3, cirrus_halo] += 0.25
            gt_mask[cirrus_halo] = self.QA_THIN_CIRRUS

            # 3. Cast shadow: strong attenuation in NIR and SWIR (0.25x reflectance)
            contaminated[:, shadow_zone] *= 0.22
            gt_mask[shadow_zone] = self.QA_CLOUD_SHADOW

        contaminated = np.clip(contaminated, 0.0, 1.0).astype(np.float32)
        return contaminated, gt_mask

    def detect_qa_mask(self, cube: np.ndarray) -> np.ndarray:
        """Detect clouds, cirrus, and cast shadows from spectral bands without ground truth."""
        C, H, W = cube.shape
        qa_mask = np.zeros((H, W), dtype=np.uint8)

        blue = cube[self.blue_idx]
        green = cube[self.green_idx]
        red = cube[self.red_idx]
        nir = cube[self.nir_idx]
        cirrus = cube[self.cirrus_idx]
        swir = cube[self.swir_idx]

        # Brightness / Whiteness test for Opaque Clouds
        vis_mean = (blue + green + red) / 3.0
        opaque_cloud = (vis_mean > 0.55) & (nir > 0.50)

        # 1380 nm Cirrus water vapor absorption spike
        thin_cirrus = (~opaque_cloud) & (cirrus > 0.22) & (blue > 0.22)

        # Cloud Shadow: Very dark in NIR and SWIR while not water
        cloud_shadow = (~opaque_cloud) & (~thin_cirrus) & (nir < 0.20) & (swir < 0.12)

        qa_mask[thin_cirrus] = self.QA_THIN_CIRRUS
        qa_mask[opaque_cloud] = self.QA_OPAQUE_CLOUD
        qa_mask[cloud_shadow] = self.QA_CLOUD_SHADOW

        return qa_mask

    def inpaint_contaminated_pixels(
        self,
        cube: np.ndarray,
        qa_mask: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Perform spatial-spectral nearest-clear-neighbor inpainting over masked pixels."""
        C, H, W = cube.shape
        cleaned = cube.copy()

        clear_positions = np.argwhere(qa_mask == self.QA_CLEAR)
        contaminated_positions = np.argwhere(qa_mask != self.QA_CLEAR)

        if len(clear_positions) == 0 or len(contaminated_positions) == 0:
            return cleaned, {"pixels_inpainted": 0}

        # Vectorized nearest-neighbor lookup from contaminated pixels to clear pixels
        for cy, cx in contaminated_positions:
            dists = (clear_positions[:, 0] - cy) ** 2 + (clear_positions[:, 1] - cx) ** 2
            # Average top-3 nearest clear neighbors for smooth transition
            nearest_idx = np.argsort(dists)[:3]
            ny = clear_positions[nearest_idx, 0]
            nx = clear_positions[nearest_idx, 1]
            cleaned[:, cy, cx] = np.mean(cube[:, ny, nx], axis=1)

        return cleaned, {"pixels_inpainted": int(len(contaminated_positions))}


class CrossSensorHarmonizer:
    """Harmonizes 204-band hyperspectral cubes to Sentinel-2 MSI Spectral Response Functions."""

    # Sentinel-2 MSI Band centers (nm) & bandwidths (FWHM nm)
    SENTINEL2_BANDS = {
        "B2_Blue": (490.0, 65.0),
        "B3_Green": (560.0, 35.0),
        "B4_Red": (665.0, 30.0),
        "B5_RedEdge1": (705.0, 15.0),
        "B6_RedEdge2": (740.0, 15.0),
        "B7_RedEdge3": (783.0, 20.0),
        "B8_NIR": (842.0, 115.0),
        "B11_SWIR1": (1610.0, 90.0),
        "B12_SWIR2": (2190.0, 180.0),
    }

    def __init__(self, num_bands: int = settings.NUM_SPECTRAL_BANDS):
        self.wavelengths = generate_wavelength_grid(num_bands=num_bands)

    def synthesize_sentinel2_cube(self, hyper_cube: np.ndarray) -> Dict[str, np.ndarray]:
        """Convolve 204-band hyperspectral reflectance with Gaussian SRF weights per Sentinel-2 band."""
        s2_bands = {}
        for band_name, (center_nm, fwhm_nm) in self.SENTINEL2_BANDS.items():
            sigma = fwhm_nm / 2.355
            weights = np.exp(-0.5 * ((self.wavelengths - center_nm) / sigma) ** 2)
            weights /= np.sum(weights) + 1e-10
            # Weighted average across spectral axis (C, H, W) -> (H, W)
            band_map = np.tensordot(weights, hyper_cube, axes=([0], [0]))
            s2_bands[band_name] = band_map.astype(np.float32)

        return s2_bands

    def compute_harmonized_indices(self, hyper_cube: np.ndarray) -> Dict[str, float]:
        """Compute Sentinel-2 calibrated vegetation indices for cross-sensor validation."""
        s2 = self.synthesize_sentinel2_cube(hyper_cube)
        red = s2["B4_Red"]
        re1 = s2["B5_RedEdge1"]
        re3 = s2["B7_RedEdge3"]
        nir = s2["B8_NIR"]

        # Normalized Difference Red Edge (NDRE): (NIR - RE1) / (NIR + RE1)
        ndre = (nir - re1) / (nir + re1 + 1e-6)
        # Red-Edge Chlorophyll Index (CI_red-edge): (RE3 / RE1) - 1
        ci_re = (re3 / (re1 + 1e-6)) - 1.0
        # Standard NDVI for comparison: (NIR - Red) / (NIR + Red)
        ndvi = (nir - red) / (nir + red + 1e-6)

        return {
            "mean_s2_ndvi": round(float(np.mean(ndvi)), 4),
            "mean_s2_ndre": round(float(np.mean(ndre)), 4),
            "mean_s2_ci_red_edge": round(float(np.mean(ci_re)), 4),
            "harmonized_bands_count": len(s2),
        }

