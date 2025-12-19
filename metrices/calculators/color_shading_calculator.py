"""Color Shading Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class ColorShadingCalculator(MetricCalculator):
    """
    Calculator for color shading (chromatic aberration) metrics.

    Analyzes color uniformity across the image using R/G and B/G ratio maps
    to detect chromatic aberration and color vignetting.
    """

    def __init__(self, corner_size_percent: float = 2.0, **config):
        """
        Initialize color shading calculator.

        Args:
            corner_size_percent: Size of corner regions as % of image height
            **config: Additional configuration
        """
        super().__init__(**config)
        self.corner_size_percent = corner_size_percent
        self.supported_metrics: Set[KPIType] = {KPIType.COLOR_SHADING}

    def get_metric_type(self) -> KPIType:
        return KPIType.COLOR_SHADING

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Color Shading (R/G and B/G Ratios)"

    def is_chart_agnostic(self) -> bool:
        return True

    def requires_reference_data(self) -> bool:
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.COLOR_SHADING,
                  **kwargs) -> Any:
        """
        Calculate color shading metrics.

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

            # Calculate region sizes
            corner_size = max(int(height * self.corner_size_percent / 100), 32)
            edge_width = max(int(width * 0.02), 10)  # 2% for edges

            # Analyze color shading
            result = self._analyze_color_shading(
                img_float, corner_size, edge_width, height, width
            )

            if not is_iq_analysis:
                # Return single score (R/G variation percentage)
                return result['rg_ratio']['variation_percent']
            else:
                result['metadata'] = {
                    'image_size': (width, height),
                    'corner_size_pixels': corner_size,
                    'edge_width_pixels': edge_width
                }
                return result

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'rg_ratio': {'variation_percent': 0.0}}
            return 0.0

    def _analyze_color_shading(
        self,
        image: np.ndarray,
        corner_size: int,
        edge_width: int,
        height: int,
        width: int
    ) -> Dict[str, Any]:
        """Analyze color shading (chromatic aberration)."""
        if len(image.shape) == 3:
            r_channel = image[:, :, 0]
            g_channel = image[:, :, 1]
            b_channel = image[:, :, 2]
        else:
            # Grayscale - no color shading
            r_channel = g_channel = b_channel = image

        # Calculate R/G and B/G ratios
        with np.errstate(divide='ignore', invalid='ignore'):
            rg_ratio = np.divide(r_channel, g_channel, out=np.zeros_like(r_channel), where=g_channel != 0)
            bg_ratio = np.divide(b_channel, g_channel, out=np.zeros_like(b_channel), where=g_channel != 0)

        # Smooth ratios using cv2.GaussianBlur
        rg_smoothed = cv2.GaussianBlur(rg_ratio, (19, 19), 3)
        bg_smoothed = cv2.GaussianBlur(bg_ratio, (19, 19), 3)

        def analyze_ratio(ratio_map, name):
            # Center value
            center_h_start = int(height * 0.45)
            center_h_end = int(height * 0.55)
            center_w_start = int(width * 0.45)
            center_w_end = int(width * 0.55)

            if center_h_end > center_h_start and center_w_end > center_w_start:
                center = ratio_map[center_h_start:center_h_end, center_w_start:center_w_end].mean()
            else:
                center = 0.0

            # Corner values
            ul = ratio_map[:corner_size, :corner_size].mean()
            ur = ratio_map[:corner_size, -corner_size:].mean()
            ll = ratio_map[-corner_size:, :corner_size].mean()
            lr = ratio_map[-corner_size:, -corner_size:].mean()
            corner_values = [ul, ur, ll, lr]

            # Edge values
            left = ratio_map[:, :edge_width].mean()
            right = ratio_map[:, -edge_width:].mean()
            top = ratio_map[:edge_width, :].mean()
            bottom = ratio_map[-edge_width:, :].mean()
            edge_values = [left, right, top, bottom]

            # Global stats
            max_ratio = np.nanmax(ratio_map)
            min_ratio = np.nanmin(ratio_map)
            variation = (max_ratio - min_ratio) / max_ratio * 100 if max_ratio != 0 else 0

            return {
                'max': float(max_ratio),
                'min': float(min_ratio),
                'center': float(center),
                'corners': {
                    'ul': float(ul), 'ur': float(ur),
                    'll': float(ll), 'lr': float(lr),
                    'worst': float(min(corner_values)),
                    'best': float(max(corner_values))
                },
                'edges': {
                    'left': float(left), 'right': float(right),
                    'top': float(top), 'bottom': float(bottom),
                    'worst': float(min(edge_values)),
                    'best': float(max(edge_values))
                },
                'variation_percent': float(variation),
                'map': ratio_map
            }

        return {
            'rg_ratio': analyze_ratio(rg_smoothed, 'R/G'),
            'bg_ratio': analyze_ratio(bg_smoothed, 'B/G')
        }
