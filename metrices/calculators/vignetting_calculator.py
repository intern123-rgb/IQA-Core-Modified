"""Vignetting Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class VignettingCalculator(MetricCalculator):
    """
    Calculator for vignetting (light falloff) metrics.

    Analyzes light falloff from center to corners/edges in f-stops,
    following industry-standard gamma-corrected calculations.
    """

    def __init__(self, gamma: float = 0.5, corner_size_percent: float = 2.0, **config):
        """
        Initialize vignetting calculator.

        Args:
            gamma: Camera gamma for f-stop calculation (default: 0.5)
            corner_size_percent: Size of corner regions as % of image height
            **config: Additional configuration
        """
        super().__init__(**config)
        self.gamma = gamma
        self.corner_size_percent = corner_size_percent
        self.supported_metrics: Set[KPIType] = {KPIType.VIGNETTING}

    def get_metric_type(self) -> KPIType:
        return KPIType.VIGNETTING

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Vignetting (Light Falloff) in f-stops"

    def is_chart_agnostic(self) -> bool:
        return True

    def requires_reference_data(self) -> bool:
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.VIGNETTING,
                  **kwargs) -> Any:
        """
        Calculate vignetting metrics.

        Args:
            image: Input image as numpy array
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            # Handle list
            if isinstance(image, list):
                image = image[0]

            # Ensure float
            if image.dtype == np.uint16:
                img_float = image.astype(float) / 65535.0
            elif image.dtype == np.uint8:
                img_float = image.astype(float) / 255.0
            else:
                img_float = image.astype(float)

            height, width = img_float.shape[:2]

            # Calculate luminance (Rec. 709)
            if len(img_float.shape) == 3:
                luminance = 0.2126 * img_float[:, :, 0] + 0.7152 * img_float[:, :, 1] + 0.0722 * img_float[:, :, 2]
            else:
                luminance = img_float

            # Smooth luminance for contour analysis
            # Use cv2.GaussianBlur instead of skimage.filters.gaussian
            # Sigma=3 roughly corresponds to ksize ~ 6*sigma + 1 = 19
            smoothed_luminance = cv2.GaussianBlur(luminance, (19, 19), 3)

            # Calculate region sizes
            corner_size = max(int(height * self.corner_size_percent / 100), 32)
            edge_width = max(int(width * 0.02), 10)  # 2% for edges

            # Find maximum luminance
            max_lum = np.max(smoothed_luminance)

            # Analyze vignetting
            result = self._analyze_vignetting(
                smoothed_luminance, max_lum, corner_size, edge_width
            )

            if not is_iq_analysis:
                # Return single score (worst corner f-stop loss, as positive value)
                return abs(result['corners_fstop']['worst'])
            else:
                result['metadata'] = {
                    'image_size': (width, height),
                    'gamma': self.gamma,
                    'corner_size_pixels': corner_size,
                    'edge_width_pixels': edge_width
                }
                return result

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'corners_fstop': {'worst': 0.0}}
            return 0.0

    def _analyze_vignetting(
        self,
        smoothed_luminance: np.ndarray,
        max_lum: float,
        corner_size: int,
        edge_width: int
    ) -> Dict[str, Any]:
        """
        Analyze vignetting (light falloff in f-stops).

        Formula: F-stop loss = log2(luminance_ratio) = 3.322 * log10(luminance_ratio)
        Pixel level = k * luminance^gamma
        Luminance = pixel_level^(1/gamma)
        """
        # Convert pixel levels to luminance using gamma
        with np.errstate(divide='ignore', invalid='ignore'):
            # Avoid negative or zero values for power
            smoothed_luminance = np.maximum(smoothed_luminance, 1e-10)
            max_lum = max(max_lum, 1e-10)

            luminance_map = np.power(smoothed_luminance, 1.0 / self.gamma)
            max_luminance = np.power(max_lum, 1.0 / self.gamma)

            # Calculate f-stop map
            luminance_ratio = luminance_map / max_luminance
            # Avoid log(0)
            luminance_ratio = np.clip(luminance_ratio, 1e-10, 1.0)
            fstop_map = 3.322 * np.log10(luminance_ratio)

        # Calculate corner f-stop values
        ul_fstop = fstop_map[:corner_size, :corner_size].mean()
        ur_fstop = fstop_map[:corner_size, -corner_size:].mean()
        ll_fstop = fstop_map[-corner_size:, :corner_size].mean()
        lr_fstop = fstop_map[-corner_size:, -corner_size:].mean()

        corner_fstops = [ul_fstop, ur_fstop, ll_fstop, lr_fstop]
        corner_mean_fstop = np.mean(corner_fstops)
        corner_worst_fstop = np.min(corner_fstops)

        # Calculate edge f-stop values
        left_fstop = fstop_map[:, :edge_width].mean()
        right_fstop = fstop_map[:, -edge_width:].mean()
        top_fstop = fstop_map[:edge_width, :].mean()
        bottom_fstop = fstop_map[-edge_width:, :].mean()

        edge_fstops = [left_fstop, right_fstop, top_fstop, bottom_fstop]
        edge_mean_fstop = np.mean(edge_fstops)
        edge_worst_fstop = np.min(edge_fstops)

        return {
            'gamma': self.gamma,
            'corners_fstop': {
                'ul': float(ul_fstop),
                'ur': float(ur_fstop),
                'll': float(ll_fstop),
                'lr': float(lr_fstop),
                'mean': float(corner_mean_fstop),
                'worst': float(corner_worst_fstop)
            },
            'edges_fstop': {
                'left': float(left_fstop),
                'right': float(right_fstop),
                'top': float(top_fstop),
                'bottom': float(bottom_fstop),
                'mean': float(edge_mean_fstop),
                'worst': float(edge_worst_fstop)
            },
            'fstop_map': fstop_map
        }
