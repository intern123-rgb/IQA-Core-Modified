"""Lateral Chromatic Aberration (LCA) Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, List, Union

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class LateralChromaticAberrationCalculator(MetricCalculator):
    """
    Calculator for Lateral Chromatic Aberration (LCA) metrics.

    Measures the pixel shift between color channels at edges.
    """

    def __init__(self, **config):
        """
        Initialize LCA calculator.

        Args:
            **config: Additional configuration
        """
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.LATERAL_CHROMATIC_ABERRATION}

    def get_metric_type(self) -> KPIType:
        """Return primary metric type."""
        return KPIType.LATERAL_CHROMATIC_ABERRATION

    def get_supported_metrics(self) -> Set[KPIType]:
        """Return all supported LCA metrics."""
        return self.supported_metrics

    def get_description(self) -> str:
        """Return metric description."""
        return "Lateral Chromatic Aberration (LCA) in pixels"

    def is_chart_agnostic(self) -> bool:
        """LCA requires slanted edges or specific patterns."""
        return False

    def requires_reference_data(self) -> bool:
        """LCA does not require reference data."""
        return False

    def _extract_roi_from_patch(self, image: np.ndarray, patch: dict) -> np.ndarray:
        """Extract ROI image data from a patch."""
        coords = patch['coordinates']
        x1, y1 = coords['x1'], coords['y1']
        x2, y2 = coords['x2'], coords['y2']
        return image[y1:y2, x1:x2]

    def _compute_edge_centroids_per_channel(self, channel: np.ndarray) -> tuple:
        """
        Compute edge centroids for a single color channel using gradient analysis.

        Args:
            channel: Single channel image (H, W)

        Returns:
            Tuple of (x_centroids, y_positions) arrays
        """
        height, width = channel.shape
        centroids_x = []
        centroids_y = []

        # For each scanline (row), find edge centroid
        for y in range(height):
            row = channel[y, :].astype(float)

            # Compute horizontal gradient (central difference)
            gradient = np.gradient(row)

            # Find edge centroid using weighted average
            # Centroid = Σ(x · |∂I/∂x|) / Σ|∂I/∂x|
            abs_gradient = np.abs(gradient)

            if np.sum(abs_gradient) > 0:  # Avoid division by zero
                x_positions = np.arange(width)
                centroid_x = np.sum(x_positions * abs_gradient) / np.sum(abs_gradient)

                centroids_x.append(centroid_x)
                centroids_y.append(y)

        return np.array(centroids_x), np.array(centroids_y)

    def _fit_edge_line(self, centroids_x: np.ndarray, centroids_y: np.ndarray) -> tuple:
        """
        Fit line to edge centroids using least squares: x = m*y + c

        Args:
            centroids_x: X-positions of centroids
            centroids_y: Y-positions of centroids

        Returns:
            Tuple of (slope, intercept)
        """
        if len(centroids_x) < 2:
            return 0.0, 0.0

        # Use least squares linear regression: x = m*y + c
        A = np.vstack([centroids_y, np.ones(len(centroids_y))]).T

        try:
            m, c = np.linalg.lstsq(A, centroids_x, rcond=None)[0]
            return float(m), float(c)
        except:
            return 0.0, 0.0

    def _calculate_lca_from_edge(self, roi: np.ndarray) -> Dict:
        """
        Calculate LCA from a slanted edge ROI using per-channel analysis.

        Implements ISO 19084 algorithm:
        1. Split into R, G, B channels
        2. Find edge centroids for each channel
        3. Fit line to centroids: x = m*y + c
        4. Calculate pixel shift as |c_R - c_G|, |c_B - c_G|

        Args:
            roi: ROI image (H, W, 3)

        Returns:
            Dictionary with LCA measurements
        """
        if len(roi.shape) != 3 or roi.shape[2] != 3:
            # Fallback for grayscale
            return {'lca_max': 0.0, 'lca_rg': 0.0, 'lca_bg': 0.0}

        # Split into color channels
        R = roi[:, :, 0]
        G = roi[:, :, 1]  # Green as reference
        B = roi[:, :, 2]

        # Compute edge centroids for each channel
        x_centroids_r, y_centroids_r = self._compute_edge_centroids_per_channel(R)
        x_centroids_g, y_centroids_g = self._compute_edge_centroids_per_channel(G)
        x_centroids_b, y_centroids_b = self._compute_edge_centroids_per_channel(B)

        # Fit lines to centroids (x = m*y + c)
        m_r, c_r = self._fit_edge_line(x_centroids_r, y_centroids_r)
        m_g, c_g = self._fit_edge_line(x_centroids_g, y_centroids_g)
        m_b, c_b = self._fit_edge_line(x_centroids_b, y_centroids_b)

        # Calculate LCA as intercept difference (pixel shift at y=0)
        # LCA_R-G = |c_R - c_G|
        # LCA_B-G = |c_B - c_G|
        lca_rg = abs(c_r - c_g)
        lca_bg = abs(c_b - c_g)
        lca_max = max(lca_rg, lca_bg)

        return {
            'lca_max': float(lca_max),
            'lca_rg': float(lca_rg),
            'lca_bg': float(lca_bg)
        }


    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.LATERAL_CHROMATIC_ABERRATION,
                  **kwargs) -> Any:
        """
        Calculate LCA metric.

        Args:
            image: Input image as numpy array
            patches: List of patch dictionaries with coordinates            mode_context: Mode context
            is_iq_analysis: If True, return full analysis data
            metric_type: Metric type
            **kwargs: Additional arguments

        Returns:
            float: Max LCA value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported LCA metric: {metric_type}")

        try:
            # Load the image
            # Image is already loaded as numpy array
            if image is None:
                raise ValueError(f"Failed to load image: {image}")

            if not patches or len(patches) == 0:
                raise ValueError("No patches provided for LCA calculation")

            # ISO 19084 compliant LCA calculation
            # Calculate per-channel edge displacements
            per_region_lca = []
            lca_red_green = []
            lca_blue_green = []

            for i, patch in enumerate(patches):
                # Extract ROI
                roi = self._extract_roi_from_patch(image, patch)

                # Calculate LCA for this region
                lca_metrics = self._calculate_lca_from_edge(roi)

                per_region_lca.append(lca_metrics['lca_max'])
                lca_red_green.append(lca_metrics['lca_rg'])
                lca_blue_green.append(lca_metrics['lca_bg'])

            max_lca = max(per_region_lca) if per_region_lca else 0.0
            mean_lca_rg = np.mean(lca_red_green) if lca_red_green else 0.0
            mean_lca_bg = np.mean(lca_blue_green) if lca_blue_green else 0.0

            if not is_iq_analysis:
                return max_lca
            else:
                return {
                    'lca_max_pixels': max_lca,
                    'lca_red_green': mean_lca_rg,
                    'lca_blue_green': mean_lca_bg,
                    'per_region_lca': per_region_lca,
                    'lca_direction': "radial"
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            if is_iq_analysis:
                return {'lca_max_pixels': 0.0}
            return 0.0
