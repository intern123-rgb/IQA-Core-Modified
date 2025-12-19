"""Veiling Glare Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class VeilingGlareCalculator(MetricCalculator):
    """
    Calculator for Veiling Glare Index (VGI) and Stray Light.
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.VEILING_GLARE}

    def get_metric_type(self) -> KPIType:
        return KPIType.VEILING_GLARE

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Veiling Glare Index (VGI) and Stray Light"

    def is_chart_agnostic(self) -> bool:
        return False

    def requires_reference_data(self) -> bool:
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.VEILING_GLARE,
                  threshold_bright: float = 0.9,
                  **kwargs) -> Any:
        """
        Calculate Veiling Glare Index (VGI) per ISO 18844.

        Args:
            image: Backlit chart image
            patches: Optional dark region patches
            threshold_bright: Threshold for bright source detection (default 0.9)

        Returns:
            VGI value or full analysis dict
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            # Ensure image is normalized to [0, 1] range
            if image.dtype == np.uint8:
                image_norm = image.astype(float) / 255.0
            else:
                image_norm = image.astype(float)
                if np.max(image_norm) > 1.0:
                    image_norm = image_norm / 255.0

            # Convert to luminance (Y channel)
            if len(image_norm.shape) == 3:
                Y = 0.299 * image_norm[:,:,0] + 0.587 * image_norm[:,:,1] + 0.114 * image_norm[:,:,2]
            else:
                Y = image_norm

            # Step 1: Segment bright source regions
            bright_mask = Y > threshold_bright

            # Expand bright regions using morphological dilation to exclude nearby areas
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
            bright_expanded = cv2.dilate(bright_mask.astype(np.uint8), kernel)

            # Step 2: Identify dark measurement regions (should be black, far from source)
            dark_mask = (Y < 0.1) & (bright_expanded == 0)

            # Step 3: Measure direct light (from bright source)
            if np.sum(bright_mask) > 0:
                L_direct = np.mean(Y[bright_mask])
            else:
                # Fallback: use brightest regions
                L_direct = np.percentile(Y, 99)

            # Step 4: Measure stray light (from dark regions)
            if np.sum(dark_mask) > 0:
                L_stray = np.mean(Y[dark_mask])
                max_stray = np.max(Y[dark_mask])
            else:
                # Fallback: use darkest regions if no proper dark mask
                L_stray = np.percentile(Y, 1)
                max_stray = np.percentile(Y, 5)

            # Step 5: Calculate VGI = L_stray / L_direct
            vgi = L_stray / L_direct if L_direct > 0 else 0.0
            max_stray_percent = (max_stray / L_direct * 100) if L_direct > 0 else 0.0

            # Create stray light heatmap (mask out bright source)
            stray_light_map = Y.copy()
            stray_light_map[bright_mask] = 0  # Mask out bright source for visualization

            if not is_iq_analysis:
                return float(vgi)
            else:
                return {
                    'veiling_glare_index': float(vgi),
                    'max_stray_light_percent': float(max_stray_percent),
                    'L_direct': float(L_direct),
                    'L_stray': float(L_stray),
                    'stray_light_map': stray_light_map,
                    'dark_region_pixels': int(np.sum(dark_mask)),
                    'bright_source_pixels': int(np.sum(bright_mask))
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'veiling_glare_index': 0.0}
            return 0.0
