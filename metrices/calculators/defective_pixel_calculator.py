"""Defective Pixel Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class DefectivePixelCalculator(MetricCalculator):
    """
    Calculator for Defective Pixel metrics per EMVA 1288.

    Detects:
    - Hot pixels (significantly brighter than neighbors)
    - Dead pixels (significantly darker than neighbors)
    - Uses statistical outlier detection (Median filter residual)
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.DEFECTIVE_PIXELS}

    def get_metric_type(self) -> KPIType:
        return KPIType.DEFECTIVE_PIXELS

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Hot and Dead Pixel Detection (Statistical)"

    def is_chart_agnostic(self) -> bool:
        return True  # Works on any uniform-ish content (dark/light frames best)

    def requires_reference_data(self) -> bool:
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.DEFECTIVE_PIXELS,
                  sigma_threshold: float = 5.0,
                  **kwargs) -> Any:
        """
        Calculate defective pixels.

        Args:
            image: Input image (Dark frame for hot pixels, Bright frame for dead pixels, or Grey)
            sigma_threshold: Number of standard deviations to consider a defect
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            # Handle list of images (e.g., temporal noise reduction before detection)
            if isinstance(image, list):
                # Average frames to reduce temporal noise
                stack = np.array([img.astype(float) for img in image])
                img_float = np.mean(stack, axis=0)
            elif isinstance(image, np.ndarray):
                img_float = image.astype(float)
            else:
                raise ValueError(f"Invalid image type: {type(image)}")

            # Convert to grayscale for detection if color
            if len(img_float.shape) == 3:
                # Detect on max deviation across channels or luminance?
                # Usually defects are per pixel (all channels) or per subpixel.
                # Let's check luminance for simplicity, or max deviation.
                # Checking luminance is safer for general defects.
                y = 0.299*img_float[:,:,0] + 0.587*img_float[:,:,1] + 0.114*img_float[:,:,2]
            else:
                y = img_float

            h, w = y.shape
            total_pixels = h * w

            # 1. Estimate background using Median Filter
            # Kernel size 5x5 is usually good to ignore single pixel defects
            bg_est = cv2.medianBlur(y.astype(np.float32), 5)

            # 2. Calculate residual (Difference)
            diff = y - bg_est

            # 3. Calculate robust statistics of residual
            # Use Median Absolute Deviation (MAD) to be robust against outliers (defects)
            median_diff = np.median(diff)
            mad = np.median(np.abs(diff - median_diff))

            # Estimate sigma from MAD (sigma approx 1.4826 * MAD)
            sigma = 1.4826 * mad

            if sigma == 0:
                sigma = np.std(diff)  # Fallback if image is perfectly flat

            threshold = sigma_threshold * sigma

            # 4. Identify defects
            # Hot: significantly brighter than background
            hot_mask = diff > threshold

            # Dead: significantly darker than background
            dead_mask = diff < -threshold

            num_hot = np.sum(hot_mask)
            num_dead = np.sum(dead_mask)
            total_defects = num_hot + num_dead

            percent_defective = (total_defects / total_pixels) * 100.0

            if not is_iq_analysis:
                return float(percent_defective)
            else:
                # Get coordinates
                # np.argwhere returns [row, col] which is [y, x]
                hot_coords_yx = np.argwhere(hot_mask)
                dead_coords_yx = np.argwhere(dead_mask)

                # Limit to a reasonable number for visualization (e.g. 2000) to avoid clutter
                # But sample randomly to show distribution, rather than just top rows (since argwhere is sorted)
                max_points = 2000

                if len(hot_coords_yx) > max_points:
                    indices = np.random.choice(len(hot_coords_yx), max_points, replace=False)
                    hot_coords_yx = hot_coords_yx[indices]

                if len(dead_coords_yx) > max_points:
                    indices = np.random.choice(len(dead_coords_yx), max_points, replace=False)
                    dead_coords_yx = dead_coords_yx[indices]

                # Swap to [x, y] format: [row, col] -> [col, row]
                hot_coords = [[int(coord[1]), int(coord[0])] for coord in hot_coords_yx]
                dead_coords = [[int(coord[1]), int(coord[0])] for coord in dead_coords_yx]

                return {
                    'defective_pixels_percent': float(percent_defective),
                    'hot_pixels': {
                        'count': int(num_hot),
                        'percent': float(num_hot / total_pixels * 100),
                        'threshold': float(threshold),
                        'locations': hot_coords
                    },
                    'dead_pixels': {
                        'count': int(num_dead),
                        'percent': float(num_dead / total_pixels * 100),
                        'threshold': float(threshold),
                        'locations': dead_coords
                    },
                    'sigma_estimated': float(sigma),
                    'threshold_value': float(threshold)
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'defective_pixels_percent': 0.0}
            return 0.0
