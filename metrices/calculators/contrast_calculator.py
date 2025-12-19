"""Contrast Calculator."""

import sys
import numpy as np
import cv2
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class ContrastCalculator(MetricCalculator):
    """
    Calculator for Contrast metrics.

    Measures:
    - Michelson Contrast: (Lmax - Lmin) / (Lmax + Lmin)
    - Contrast Ratio: Lmax / Lmin
    - Weber Contrast: (L - Lb) / Lb (optional)
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.CONTRAST_ERROR}

    def get_metric_type(self) -> KPIType:
        return KPIType.CONTRAST_ERROR

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Contrast Ratio and Michelson Contrast"

    def is_chart_agnostic(self) -> bool:
        return True

    def requires_reference_data(self) -> bool:
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.CONTRAST_ERROR,
                  **kwargs) -> Any:
        """
        Calculate Contrast metrics.

        Args:
            image: Input image
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            # Handle list
            if isinstance(image, list):
                image = image[0]

            # Convert to luminance
            if len(image.shape) == 3:
                # Chart processors pass RGB images (already converted from BGR)
                # Standard luminance: 0.299R + 0.587G + 0.114B
                y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                y = image

            # Ensure float
            y = y.astype(float)

            # Robust min/max using percentiles
            l_min = np.percentile(y, 1)
            l_max = np.percentile(y, 99)

            if l_min < 0: l_min = 0

            # Michelson Contrast
            if (l_max + l_min) > 0:
                michelson = (l_max - l_min) / (l_max + l_min)
            else:
                michelson = 0.0

            # Contrast Ratio
            if l_min > 0:
                ratio = l_max / l_min
            else:
                ratio = l_max if l_max > 0 else 1.0 # Avoid inf

            # Weber Contrast (assuming Lmin is background)
            if l_min > 0:
                weber = (l_max - l_min) / l_min
            else:
                weber = 0.0

            if not is_iq_analysis:
                return float(michelson)
            else:
                return {
                    'michelson_contrast': float(michelson),
                    'contrast_ratio': float(ratio),
                    'weber_contrast': float(weber),
                    'l_max': float(l_max),
                    'l_min': float(l_min)
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'michelson_contrast': 0.0}
            return 0.0
