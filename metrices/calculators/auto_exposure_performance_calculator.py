"""Auto Exposure Performance Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, List, Union
import os

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class AutoExposurePerformanceCalculator(MetricCalculator):
    """
    Calculator for Auto Exposure (AE) Performance metrics per ISO 14524.

    Measures:
    - NPL (Normalized Pixel Level) tracking
    - Settling time
    - Rise time
    - Over shoot
    - Exposure accuracy
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.AUTO_EXPOSURE_PERFORMANCE}

    def get_metric_type(self) -> KPIType:
        return KPIType.AUTO_EXPOSURE_PERFORMANCE

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Auto Exposure Settling Time and Accuracy per ISO 14524"

    def is_chart_agnostic(self) -> bool:
        return True

    def requires_reference_data(self) -> bool:
        return True  # Needs timestamps and target exposure

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.AUTO_EXPOSURE_PERFORMANCE,
                  timestamps_ms: List[float] = None,
                  target_npl: float = 0.18,
                  **kwargs) -> Any:
        """
        Calculate AE performance from video sequence with lighting change.

        Args:
            image: List of frame images
            timestamps_ms: Timestamp for each frame in milliseconds
            target_npl: Target Normalized Pixel Level (default 0.18 for 18% gray)
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            # Handle frames
            frames = []
            if isinstance(image, list):
                frames = image
            elif isinstance(image, np.ndarray):
                frames = [image]

            if len(frames) < 2:
                raise ValueError("Need at least 2 frames for AE analysis")

            # Generate timestamps if not provided
            if timestamps_ms is None:
                timestamps_ms = [i * 33.33 for i in range(len(frames))]  # Assume 30fps

            # Calculate NPL (Normalized Pixel Level) for each frame
            npls = []
            for frame in frames:
                # Convert to luminance if color
                if len(frame.shape) == 3:
                    y = 0.299*frame[:,:,0] + 0.587*frame[:,:,1] + 0.114*frame[:,:,2]
                else:
                    y = frame

                # NPL = mean luminance / max value
                npl = np.mean(y) / 255.0
                npls.append(npl)

            npls = np.array(npls)
            times = np.array(timestamps_ms)

            # Find when lighting change occurs (assume midpoint or detect step)
            # Detect largest change
            diffs = np.abs(np.diff(npls))
            change_idx = np.argmax(diffs) + 1

            # Final NPL (average of last 10 frames for stability)
            final_npl = np.mean(npls[-10:]) if len(npls) >= 10 else npls[-1]

            # Settling time: time to reach ±5% of final value
            tolerance = 0.05 * final_npl
            settled_mask = np.abs(npls[change_idx:] - final_npl) < tolerance

            if np.any(settled_mask):
                settled_idx = np.where(settled_mask)[0][0] + change_idx
                settling_time = times[settled_idx] - times[change_idx]
            else:
                settling_time = times[-1] - times[change_idx]

            # Rise time: 10% to 90% of response
            initial_npl = npls[change_idx]
            delta = final_npl - initial_npl

            if abs(delta) > 0.01:  # Significant change
                level_10 = initial_npl + 0.1 * delta
                level_90 = initial_npl + 0.9 * delta

                t_10_idx = np.where(npls >= level_10)[0]
                t_90_idx = np.where(npls >= level_90)[0]

                if len(t_10_idx) > 0 and len(t_90_idx) > 0:
                    rise_time = times[t_90_idx[0]] - times[t_10_idx[0]]
                else:
                    rise_time = 0.0
            else:
                rise_time = 0.0

            # Overshoot
            if delta > 0:  # Brightening
                max_npl = np.max(npls[change_idx:])
                overshoot_pct = ((max_npl - final_npl) / final_npl) * 100 if final_npl > 0 else 0
            else:  # Darkening
                min_npl = np.min(npls[change_idx:])
                overshoot_pct = ((final_npl - min_npl) / final_npl) * 100 if final_npl > 0 else 0

            overshoot_pct = abs(overshoot_pct)

            # Exposure accuracy in f-stops
            exp_error_fstops = np.log2(final_npl / target_npl) if target_npl > 0 else 0

            # Stability (std of last 10 frames)
            stability_std = np.std(npls[-10:]) if len(npls) >= 10 else 0

            if not is_iq_analysis:
                return float(settling_time)
            else:
                return {
                    'ae_settling_time_ms': float(settling_time),
                    'ae_rise_time_ms': float(rise_time),
                    'ae_overshoot_percent': float(overshoot_pct),
                    'exposure_accuracy_fstops': float(exp_error_fstops),
                    'ae_stability_std': float(stability_std),
                    'npl_final': float(final_npl),
                    'npl_target': float(target_npl),
                    'npl_time_series': npls.tolist()
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'ae_settling_time_ms': 0.0}
            return 0.0
