"""PRNU Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class PRNUCalculator(MetricCalculator):
    """
    Calculator for Photo Response Non-Uniformity (PRNU) metrics per ISO 17957 / EMVA 1288.

    Measures pixel-to-pixel sensitivity variation (fixed pattern noise)
    by removing low-frequency shading (vignetting).
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.PRNU}

    def get_metric_type(self) -> KPIType:
        return KPIType.PRNU

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Photo Response Non-Uniformity (PRNU)"

    def is_chart_agnostic(self) -> bool:
        return True  # Needs flat field

    def requires_reference_data(self) -> bool:
        return False

    def _calculate_channel_prnu(self, channel: np.ndarray) -> float:
        """
        Calculate PRNU for a single channel using high-pass filtering.
        PRNU = std(Image - LowPass(Image)) / mean(Image)
        """
        # Ensure float
        img_float = channel.astype(float)

        mean_val = np.mean(img_float)
        if mean_val == 0:
            return 0.0

        # Low-pass filter to estimate shading (vignetting)
        # Kernel size should be large enough to smooth out pixel variations
        # but preserve shading. e.g., 5% of image width.
        h, w = channel.shape
        ksize = int(min(h, w) * 0.05) | 1  # Ensure odd

        # Gaussian blur for low-pass
        shading = cv2.GaussianBlur(img_float, (ksize, ksize), 0)

        # High-frequency component (Pixel variations)
        # We can use subtraction or division. EMVA 1288 often uses difference from mean,
        # but to remove shading, we look at the residual.
        # Residual = Image - Shading
        residual = img_float - shading

        # Spatial standard deviation of residual
        # Note: This includes temporal noise if single frame.
        # Ideally should average multiple frames to remove temporal noise.
        std_dev = np.std(residual)

        # PRNU %
        prnu = (std_dev / mean_val) * 100.0
        return float(prnu)

    def _calculate_spatial_map(self, channel: np.ndarray, grid_size: int = 8) -> Dict[str, Any]:
        """
        Calculate PRNU spatial map - a 2D grid of local PRNU values.

        This shows the spatial distribution of pixel response non-uniformity
        across the sensor, useful for identifying localized defects or patterns.

        Args:
            channel: Single channel image (luminance or grayscale)
            grid_size: Number of cells in each dimension (default 8x8)

        Returns:
            Dictionary with spatial_map (2D list), statistics, and histogram
        """
        img_float = channel.astype(float)
        h, w = img_float.shape

        # Calculate cell dimensions
        cell_h = h // grid_size
        cell_w = w // grid_size

        if cell_h < 10 or cell_w < 10:
            # Image too small for meaningful spatial map
            return {'spatial_map': [], 'histogram': {}, 'mean': 0, 'std_dev': 0, 'max_deviation': 0}

        # Calculate global mean for reference
        global_mean = np.mean(img_float)
        if global_mean == 0:
            return {'spatial_map': [], 'histogram': {}, 'mean': 0, 'std_dev': 0, 'max_deviation': 0}

        spatial_map = []
        all_deviations = []

        for i in range(grid_size):
            row = []
            for j in range(grid_size):
                # Extract cell
                y_start = i * cell_h
                y_end = (i + 1) * cell_h if i < grid_size - 1 else h
                x_start = j * cell_w
                x_end = (j + 1) * cell_w if j < grid_size - 1 else w

                cell = img_float[y_start:y_end, x_start:x_end]

                # Calculate local PRNU for this cell
                cell_mean = np.mean(cell)
                cell_std = np.std(cell)

                if cell_mean > 0:
                    # Deviation from global mean as percentage
                    deviation = abs(cell_mean - global_mean) / global_mean * 100
                    # Local noise contribution
                    local_prnu = (cell_std / cell_mean) * 100
                    # Combined metric (weighted average)
                    combined = (deviation * 0.6 + local_prnu * 0.4)
                else:
                    combined = 0.0

                row.append(float(combined))
                all_deviations.append(combined)

            spatial_map.append(row)

        # Calculate histogram for distribution visualization
        all_deviations = np.array(all_deviations)
        hist_counts, hist_edges = np.histogram(all_deviations, bins=10)
        histogram = {
            'bins': [float((hist_edges[i] + hist_edges[i+1]) / 2) for i in range(len(hist_counts))],
            'counts': [int(c) for c in hist_counts]
        }

        return {
            'spatial_map': spatial_map,
            'histogram': histogram,
            'mean': float(np.mean(all_deviations)),
            'std_dev': float(np.std(all_deviations)),
            'max_deviation': float(np.max(all_deviations)),
            'min_deviation': float(np.min(all_deviations)),
            'grid_size': grid_size
        }

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.PRNU,
                  **kwargs) -> Any:
        """
        Calculate PRNU from flat field image(s).

        Args:
            image: Flat field image (or list of images for temporal averaging)
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            # Handle multiple frames (temporal averaging) to isolate fixed pattern
            if isinstance(image, list):
                # Average frames to reduce temporal noise
                # Convert all to float and mean
                stack = np.array([img.astype(float) for img in image])
                avg_image = np.mean(stack, axis=0)
                # Normalize to original range if needed, or keep as float
                image_to_process = avg_image
            elif isinstance(image, np.ndarray):
                image_to_process = image
            else:
                raise ValueError(f"Invalid image type: {type(image)}")

            if image_to_process is None:
                raise ValueError("No image provided")

            results = {}

            # Split channels
            if len(image_to_process.shape) == 3:
                b, g, r = cv2.split(image_to_process)

                # Luminance (Rec. 601 or 709)
                y = 0.299*r + 0.587*g + 0.114*b

                results['prnu_r'] = self._calculate_channel_prnu(r)
                results['prnu_g'] = self._calculate_channel_prnu(g)
                results['prnu_b'] = self._calculate_channel_prnu(b)
                results['prnu_y'] = self._calculate_channel_prnu(y)

                # Primary metric is usually Green or Luminance
                main_prnu = results['prnu_y']

                # Calculate spatial map for luminance channel
                luminance_channel = y
            else:
                # Grayscale
                main_prnu = self._calculate_channel_prnu(image_to_process)
                results['prnu_y'] = main_prnu
                luminance_channel = image_to_process

            if not is_iq_analysis:
                return float(main_prnu)
            else:
                # Add spatial map for IQ analysis mode (used for heatmap visualization)
                spatial_data = self._calculate_spatial_map(luminance_channel, grid_size=8)
                results['spatial_map'] = spatial_data.get('spatial_map', [])
                results['histogram'] = spatial_data.get('histogram', {})
                results['mean'] = spatial_data.get('mean', 0)
                results['std_dev'] = spatial_data.get('std_dev', 0)
                results['max_deviation'] = spatial_data.get('max_deviation', 0)
                results['min_deviation'] = spatial_data.get('min_deviation', 0)
                results['grid_size'] = spatial_data.get('grid_size', 8)
                return results

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'prnu_y': 0.0}
            return 0.0
