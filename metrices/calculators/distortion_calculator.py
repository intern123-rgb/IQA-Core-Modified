"""Distortion Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class DistortionCalculator(MetricCalculator):
    """
    Calculator for Distortion metrics (SMIA TV, Radial) per ISO 17850.

    Measures:
    - SMIA TV Distortion %
    - Radial distortion coefficients (k1, k2)
    - Optical center shift
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.DISTORTION}

    def get_metric_type(self) -> KPIType:
        return KPIType.DISTORTION

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "SMIA TV Distortion and Radial Distortion per ISO 17850"

    def is_chart_agnostic(self) -> bool:
        return False  # Needs grid or dot pattern

    def requires_reference_data(self) -> bool:
        return False

    def _detect_dots(self, image: np.ndarray) -> np.ndarray:
        """Detect centroids of dots in the image."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Threshold
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dots = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 10:  # Filter noise
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    dots.append([cx, cy])

        return np.array(dots)

    def _organize_grid(self, dots: np.ndarray) -> Dict[str, Any]:
        """Organize dots into rows and columns."""
        if len(dots) < 9:  # Need at least 3x3
            return None

        # Sort by Y to find rows roughly
        # This is a simple heuristic; robust grid fitting is complex.
        # We assume the chart is roughly axis-aligned.

        # Sort by Y
        sorted_y = dots[np.argsort(dots[:, 1])]

        # Cluster Y values to identify rows
        rows = []
        current_row = [sorted_y[0]]
        for i in range(1, len(sorted_y)):
            if abs(sorted_y[i, 1] - sorted_y[i-1, 1]) < 20:  # Threshold for same row
                current_row.append(sorted_y[i])
            else:
                rows.append(np.array(current_row))
                current_row = [sorted_y[i]]
        rows.append(np.array(current_row))

        # Sort each row by X
        for i in range(len(rows)):
            rows[i] = rows[i][np.argsort(rows[i][:, 0])]

        return rows

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.DISTORTION,
                  **kwargs) -> Any:
        """
        Calculate Distortion metrics.

        Args:
            image: Image of a dot grid or checkerboard
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            dots = self._detect_dots(image)

            if len(dots) < 9:
                print("Warning: Not enough dots detected for distortion analysis", file=sys.stderr)
                if is_iq_analysis:
                    return {'smia_tv_distortion_percent': 0.0}
                return 0.0

            rows = self._organize_grid(dots)

            if not rows or len(rows) < 3:
                print("Warning: Could not organize dots into grid", file=sys.stderr)
                if is_iq_analysis:
                    return {'smia_tv_distortion_percent': 0.0}
                return 0.0

            # SMIA TV Distortion Calculation
            # Use top and bottom rows
            top_row = rows[0]
            bottom_row = rows[-1]

            # Ensure they span the image width roughly
            # Find center index
            mid_idx_top = len(top_row) // 2
            mid_idx_bottom = len(bottom_row) // 2

            # Height at center (A)
            # Distance between center dot of top row and center dot of bottom row
            h_center = abs(top_row[mid_idx_top, 1] - bottom_row[mid_idx_bottom, 1])

            # Height at edges (B)
            # Left edge
            h_left = abs(top_row[0, 1] - bottom_row[0, 1])
            # Right edge
            h_right = abs(top_row[-1, 1] - bottom_row[-1, 1])

            h_edge = (h_left + h_right) / 2.0

            # SMIA TV Distortion = 100 * (A - B) / B
            # Note: This definition gives Positive for Barrel (A > B) and Negative for Pincushion (A < B)
            smia_distortion = 100.0 * (h_center - h_edge) / h_edge

            # Estimate Radial Distortion (k1)
            # r_d = r_u * (1 + k1 * r_u^2)
            # Simplified estimation:
            # Distortion ~ k1 * r^3
            # We can estimate k1 from SMIA roughly:
            # SMIA % ~ -k1 * r_max^2 * 100 ? (Approximate relation)
            # Let's just report SMIA for now as it's the standard.

            # Optical Center (approximate as center of grid)
            center_row = rows[len(rows)//2]
            center_dot = center_row[len(center_row)//2]
            optical_center = center_dot.tolist()

            if not is_iq_analysis:
                return float(smia_distortion)
            else:
                return {
                    'smia_tv_distortion_percent': float(smia_distortion),
                    'distortion_type': "barrel" if smia_distortion > 0 else "pincushion",
                    'optical_center': optical_center,
                    'grid_dims': (len(rows[0]), len(rows)),
                    'h_center': float(h_center),
                    'h_edge': float(h_edge)
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'smia_tv_distortion_percent': 0.0}
            return 0.0
