"""Auto White Balance Performance Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, List, Union
import os

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class AutoWhiteBalancePerformanceCalculator(MetricCalculator):
    """
    Calculator for Auto White Balance (AWB) Performance metrics.

    Measures:
    - CCT (Correlated Color Temperature) accuracy
    - AWB settling time
    - Color cast in neutral regions
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.AUTO_WHITE_BALANCE_PERFORMANCE}

    def get_metric_type(self) -> KPIType:
        return KPIType.AUTO_WHITE_BALANCE_PERFORMANCE

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Auto White Balance Settling Time and Accuracy"

    def is_chart_agnostic(self) -> bool:
        return False  # Needs gray card or neutral target

    def requires_reference_data(self) -> bool:
        return True  # Target CCT or neutral reference

    def _calculate_cct_mccamy(self, r: float, g: float, b: float) -> float:
        """
        Calculate CCT using McCamy's formula.
        Assumes RGB is in sRGB or similar linear space.
        """
        # Convert RGB to CIE XYZ (Approximate for sRGB D65)
        # Using sRGB to XYZ matrix
        X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
        Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
        Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

        if (X + Y + Z) == 0:
            return 0.0

        # Calculate chromaticity coordinates
        x = X / (X + Y + Z)
        y = Y / (X + Y + Z)

        # McCamy's formula
        if y > 0:
            n = (x - 0.3320) / (0.1858 - y)
            cct = 449.0 * n**3 + 3525.0 * n**2 + 6823.3 * n + 5520.33
            return float(cct)
        return 0.0

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.AUTO_WHITE_BALANCE_PERFORMANCE,
                  timestamps_ms: List[float] = None,
                  target_cct: float = 6500.0,
                  **kwargs) -> Any:
        """
        Calculate AWB performance from video sequence.

        Args:
            image: List of frame images
            timestamps_ms: Timestamp for each frame in milliseconds
            target_cct: Target Correlated Color Temperature (e.g., 6500K)
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            frames = []
            if isinstance(image, list):
                frames = image
            elif isinstance(image, np.ndarray):
                frames = [image]

            if not frames:
                raise ValueError("No frames provided for AWB analysis")

            # Generate timestamps if not provided
            if timestamps_ms is None:
                timestamps_ms = [i * 33.33 for i in range(len(frames))]

            cct_trace = []
            rg_trace = []
            bg_trace = []

            for frame in frames:
                # Analyze center region (neutral target assumed)
                h, w = frame.shape[:2]
                center = frame[h//2-50:h//2+50, w//2-50:w//2+50]

                if len(frame.shape) == 3:
                    mean_b, mean_g, mean_r = cv2.mean(center)[:3]
                else:
                    # Grayscale, can't calc AWB
                    mean_b = mean_g = mean_r = cv2.mean(center)[0]

                # Normalize to 0-1
                r_norm = mean_r / 255.0
                g_norm = mean_g / 255.0
                b_norm = mean_b / 255.0

                cct = self._calculate_cct_mccamy(r_norm, g_norm, b_norm)
                cct_trace.append(cct)

                rg = mean_r / mean_g if mean_g > 0 else 0
                bg = mean_b / mean_g if mean_g > 0 else 0
                rg_trace.append(rg)
                bg_trace.append(bg)

            # Analyze settling
            final_cct = np.mean(cct_trace[-10:]) if len(cct_trace) >= 10 else cct_trace[-1]

            # Find time to settle within ±10% of final CCT (AWB is noisier than AE)
            tolerance = 0.10 * final_cct
            times = np.array(timestamps_ms)

            # Detect change point (max derivative)
            diffs = np.abs(np.diff(cct_trace))
            change_idx = np.argmax(diffs) + 1 if len(diffs) > 0 else 0

            settled_mask = np.abs(np.array(cct_trace[change_idx:]) - final_cct) < tolerance

            if np.any(settled_mask):
                settled_idx = np.where(settled_mask)[0][0] + change_idx
                settling_time = times[settled_idx] - times[change_idx]
            else:
                settling_time = times[-1] - times[change_idx]

            # CCT Error
            cct_error = abs(final_cct - target_cct)

            # Color cast (deviation from 1.0 for R/G and B/G on neutral)
            final_rg = np.mean(rg_trace[-10:]) if len(rg_trace) >= 10 else rg_trace[-1]
            final_bg = np.mean(bg_trace[-10:]) if len(bg_trace) >= 10 else bg_trace[-1]

            color_cast_error = np.sqrt((final_rg - 1.0)**2 + (final_bg - 1.0)**2)

            if not is_iq_analysis:
                return float(settling_time)
            else:
                return {
                    'awb_settling_time_ms': float(settling_time),
                    'cct_measured_kelvin': float(final_cct),
                    'cct_error_kelvin': float(cct_error),
                    'color_cast_error': float(color_cast_error),
                    'rg_ratio_final': float(final_rg),
                    'bg_ratio_final': float(final_bg),
                    'cct_trace': cct_trace
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'awb_settling_time_ms': 0.0}
            return 0.0
