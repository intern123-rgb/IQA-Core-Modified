"""Flare Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class FlareCalculator(MetricCalculator):
    """
    Calculator for IEEE 2020 Flare metrics.
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.FLARE}

    def get_metric_type(self) -> KPIType:
        return KPIType.FLARE

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "IEEE 2020 Flare Metrics (Method A/B)"

    def is_chart_agnostic(self) -> bool:
        return False

    def requires_reference_data(self) -> bool:
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.FLARE,
                  method: str = 'both',
                  mask_radius: int = 50,
                  **kwargs) -> Any:
        """
        Calculate IEEE 2020 Flare metrics (Method A and/or B).

        Args:
            image: Test image with bright sources
            method: 'a', 'b', or 'both' for IEEE 2020 methods
            mask_radius: Radius for Method B masking (pixels)

        Returns:
            Flare value or full analysis dict
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            # Normalize image to [0, 1]
            if image.dtype == np.uint8:
                image_norm = image.astype(float) / 255.0
            else:
                image_norm = image.astype(float)
                if np.max(image_norm) > 1.0:
                    image_norm = image_norm / 255.0

            # Convert to luminance
            if len(image_norm.shape) == 3:
                Y = 0.299 * image_norm[:,:,0] + 0.587 * image_norm[:,:,1] + 0.114 * image_norm[:,:,2]
            else:
                Y = image_norm

            results = {}

            # Method A: Single bright source, contrast reduction
            if method in ['a', 'both']:
                # Detect bright source (assume center region or brightest area)
                h, w = Y.shape
                center_region = Y[h//4:3*h//4, w//4:3*w//4]

                # Measure contrast in region around source
                L_max = np.percentile(center_region, 99)
                L_min = np.percentile(center_region, 1)

                # Measured contrast (Michelson)
                contrast_measured = (L_max - L_min) / (L_max + L_min) if (L_max + L_min) > 0 else 0.0

                # Expected contrast without flare (ideal = high contrast)
                contrast_ideal = 0.95

                # Flare Method A = reduction in contrast
                flare_a = 1.0 - (contrast_measured / contrast_ideal) if contrast_ideal > 0 else 0.0
                flare_a = max(0.0, min(1.0, flare_a))  # Clamp to [0, 1]

                results['ieee_2020_flare_method_a'] = float(flare_a)
                results['contrast_reduction_percent'] = float(flare_a * 100)

            # Method B: Multiple sources with mask
            if method in ['b', 'both']:
                # Detect bright sources (threshold-based)
                bright_threshold = 0.8
                bright_sources = Y > bright_threshold

                # Create mask around sources using dilation
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                  (2*mask_radius+1, 2*mask_radius+1))
                masked_region = cv2.dilate(bright_sources.astype(np.uint8), kernel)

                # Measurement area: outside masked region, in darker areas
                measurement_area = (masked_region == 0) & (Y < 0.5)

                if np.sum(measurement_area) > 0:
                    # Measure stray light in measurement area
                    stray_light = np.mean(Y[measurement_area])
                else:
                    stray_light = 0.0

                # Reference luminance (from bright sources)
                if np.sum(bright_sources) > 0:
                    L_reference = np.mean(Y[bright_sources])
                else:
                    L_reference = np.max(Y)

                # Flare Method B = stray light ratio
                flare_b = stray_light / L_reference if L_reference > 0 else 0.0

                results['ieee_2020_flare_method_b'] = float(flare_b)
                results['bright_source_count'] = int(cv2.connectedComponents(bright_sources.astype(np.uint8))[0] - 1)

            # Add common metadata
            results['flare_pattern'] = 'radial'  # Typically radial from source

            if not is_iq_analysis:
                # Return Method A if available, else Method B
                return results.get('ieee_2020_flare_method_a',
                                  results.get('ieee_2020_flare_method_b', 0.0))
            else:
                return results

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'ieee_2020_flare_method_a': 0.0}
            return 0.0
