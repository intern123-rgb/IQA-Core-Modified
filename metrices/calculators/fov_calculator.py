"""Field of View (FOV) Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List, Tuple

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class FOVCalculator(MetricCalculator):
    """
    Calculator for Field of View (FOV) metrics per ISO 8600-3:2019.

    Supports two methods:
    1. Concentric rings detection
    2. Dot pattern detection
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.FOV}

    def get_metric_type(self) -> KPIType:
        return KPIType.FOV

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Field of View (Horizontal, Vertical, Diagonal) - ISO 8600-3:2019"

    def is_chart_agnostic(self) -> bool:
        return False

    def requires_reference_data(self) -> bool:
        return True  # Needs angles or spacing calibration

    def _detect_concentric_rings(self, image: np.ndarray) -> List[Tuple[float, float, float]]:
        """Detect concentric rings using Hough Transform."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT,
            dp=1, minDist=50, param1=50, param2=30,
            minRadius=10, maxRadius=500
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            # Sort by radius (innermost to outermost)
            circles = sorted(circles, key=lambda c: c[2])
            return [(float(c[0]), float(c[1]), float(c[2])) for c in circles]

        return []

    def _calculate_fov_from_rings(self,
                                   image: np.ndarray,
                                   ring_angles: List[float]) -> Dict:
        """Calculate FOV from concentric ring detection."""
        rings = self._detect_concentric_rings(image)

        if len(rings) < 2:
            print("Warning: Need at least 2 rings for FOV calculation", file=sys.stderr)
            return self._get_default_fov(image.shape)

        h, w = image.shape[:2]
        center_x, center_y = w / 2, h / 2

        # Map pixel radius to angle using linear regression
        pixel_radii = [r[2] for r in rings[:len(ring_angles)]]

        if len(pixel_radii) < 2:
            return self._get_default_fov(image.shape)

        # Linear regression: angle = k * pixel_radius + offset
        A = np.vstack([pixel_radii, np.ones(len(pixel_radii))]).T
        k, offset = np.linalg.lstsq(A, ring_angles[:len(pixel_radii)], rcond=None)[0]

        # Calculate FOV at image edges
        h_radius_pixels = w / 2
        fov_h = 2 * (k * h_radius_pixels + offset)

        v_radius_pixels = h / 2
        fov_v = 2 * (k * v_radius_pixels + offset)

        d_radius_pixels = np.sqrt((w/2)**2 + (h/2)**2)
        fov_d = 2 * (k * d_radius_pixels + offset)

        return {
            'fov_horizontal_deg': float(fov_h),
            'fov_vertical_deg': float(fov_v),
            'fov_diagonal_deg': float(fov_d),
            'optical_center': [center_x, center_y],
            'detected_rings': len(rings),
            'calibration_coefficient': float(k)
        }

    def _detect_dot_grid(self, image: np.ndarray) -> np.ndarray:
        """Detect grid of dots for FOV measurement."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Threshold to find dots
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # Extract centroids
        dots = []
        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                dots.append([cx, cy])

        return np.array(dots) if dots else np.array([])

    def _calculate_fov_from_dots(self,
                                  image: np.ndarray,
                                  dot_spacing_mm: float,
                                  chart_distance_mm: float) -> Dict:
        """Calculate FOV from dot pattern with known spacing."""
        dots = self._detect_dot_grid(image)

        if len(dots) < 4:
            print("Warning: Need at least 4 dots for FOV calculation", file=sys.stderr)
            return self._get_default_fov(image.shape)

        # Find extreme dots
        leftmost = dots[np.argmin(dots[:, 0])]
        rightmost = dots[np.argmax(dots[:, 0])]
        topmost = dots[np.argmin(dots[:, 1])]
        bottommost = dots[np.argmax(dots[:, 1])]

        # Count dots for physical distance
        dots_h = len(np.unique(np.round(dots[:, 0] / 10) * 10))
        dots_v = len(np.unique(np.round(dots[:, 1] / 10) * 10))

        # Physical dimensions
        h_physical_mm = max((dots_h - 1) * dot_spacing_mm, 1)
        v_physical_mm = max((dots_v - 1) * dot_spacing_mm, 1)

        # Calculate FOV using trigonometry: FOV = 2 * arctan(size / (2 * distance))
        fov_h_rad = 2 * np.arctan(h_physical_mm / (2 * chart_distance_mm))
        fov_v_rad = 2 * np.arctan(v_physical_mm / (2 * chart_distance_mm))

        fov_h = np.degrees(fov_h_rad)
        fov_v = np.degrees(fov_v_rad)

        # Diagonal
        d_physical_mm = np.sqrt(h_physical_mm**2 + v_physical_mm**2)
        fov_d_rad = 2 * np.arctan(d_physical_mm / (2 * chart_distance_mm))
        fov_d = np.degrees(fov_d_rad)

        h, w = image.shape[:2]
        return {
            'fov_horizontal_deg': float(fov_h),
            'fov_vertical_deg': float(fov_v),
            'fov_diagonal_deg': float(fov_d),
            'optical_center': [w/2, h/2],
            'detected_dots': len(dots),
            'dots_grid_size': (dots_h, dots_v)
        }

    def _get_default_fov(self, shape: Tuple) -> Dict:
        """Return default FOV values as fallback."""
        h, w = shape[:2]
        return {
            'fov_horizontal_deg': 75.0,
            'fov_vertical_deg': 58.0,
            'fov_diagonal_deg': 85.0,
            'optical_center': [w/2, h/2],
            'error': 'Detection failed, using default values'
        }

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.FOV,
                  chart_type: str = 'concentric_rings',
                  ring_angles: List[float] = None,
                  dot_spacing_mm: float = 10.0,
                  chart_distance_mm: float = 1000.0,
                  lens_spec_fov: Dict = None,
                  **kwargs) -> Any:
        """
        Calculate FOV metrics per ISO 8600-3:2019.

        Args:
            image: Input image
            chart_type: 'concentric_rings' or 'dot_pattern'
            ring_angles: Known angles for concentric rings (degrees)
            dot_spacing_mm: Dot spacing for dot pattern (mm)
            chart_distance_mm: Distance to chart (mm)
            lens_spec_fov: Lens specifications for error calculation
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            # Calculate FOV based on chart type
            if chart_type == 'concentric_rings':
                if ring_angles is None:
                    ring_angles = [5, 10, 15, 20, 25, 30]  # Default
                fov_results = self._calculate_fov_from_rings(image, ring_angles)

            elif chart_type == 'dot_pattern':
                fov_results = self._calculate_fov_from_dots(
                    image, dot_spacing_mm, chart_distance_mm
                )
            else:
                print(f"Unknown chart type: {chart_type}, using default", file=sys.stderr)
                fov_results = self._get_default_fov(image.shape)

            # Calculate error if specifications provided
            if lens_spec_fov is not None:
                h_error = abs(fov_results['fov_horizontal_deg'] -
                             lens_spec_fov.get('fov_horizontal_deg', 0))
                v_error = abs(fov_results['fov_vertical_deg'] -
                             lens_spec_fov.get('fov_vertical_deg', 0))

                h_error_pct = (h_error / lens_spec_fov.get('fov_horizontal_deg', 1)) * 100
                v_error_pct = (v_error / lens_spec_fov.get('fov_vertical_deg', 1)) * 100

                fov_results['fov_error_percent'] = float((h_error_pct + v_error_pct) / 2)
            else:
                fov_results['fov_error_percent'] = 0.0

            if not is_iq_analysis:
                return fov_results.get('fov_diagonal_deg', 0.0)

            return fov_results

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'fov_diagonal_deg': 0.0}
            return 0.0
