"""ISO Sensitivity Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class ISOSensitivityCalculator(MetricCalculator):
    """
    Calculator for ISO Sensitivity metrics per ISO 12232:2019.

    Calculates:
    - REI (Recommended Exposure Index)
    - SOS (Standard Output Sensitivity)
    - ISO speed error vs claimed value
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.ISO_SENSITIVITY}

    def get_metric_type(self) -> KPIType:
        return KPIType.ISO_SENSITIVITY

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "ISO Speed, REI, and SOS per ISO 12232:2019"

    def is_chart_agnostic(self) -> bool:
        return False  # Needs step chart

    def requires_reference_data(self) -> bool:
        return True  # Needs exposure info

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.ISO_SENSITIVITY,
                  exposure_lux_s: float = None,
                  claimed_iso: int = 400,
                  **kwargs) -> Any:
        """
        Calculate ISO sensitivity per ISO 12232:2019.

        Args:
            image: Step chart image
            patches: Gray patches (sorted dark to light)
            exposure_lux_s: Exposure in lux·seconds
            claimed_iso: Claimed ISO speed from camera
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            if not patches or len(patches) == 0:
                raise ValueError("No patches provided for ISO calculation")

            if exposure_lux_s is None:
                print("Warning: No exposure data provided, using default", file=sys.stderr)
                exposure_lux_s = 0.1  # Default fallback

            # Find middle gray patch (18% gray, typically middle of range)
            midgray_idx = len(patches) // 2
            midgray_patch = patches[midgray_idx]

            # Extract patch
            coords = midgray_patch['coordinates']
            patch_img = image[coords['y1']:coords['y2'], coords['x1']:coords['x2']]

            # Convert to luminance
            if len(patch_img.shape) == 3:
                Y = 0.299*patch_img[:,:,0] + 0.587*patch_img[:,:,1] + 0.114*patch_img[:,:,2]
            else:
                Y = patch_img

            mean_Y = np.mean(Y)

            # Normalized pixel level (0-1)
            npl_midgray = mean_Y / 255.0 if mean_Y <= 255 else mean_Y

            # REI (Recommended Exposure Index) per ISO 12232
            # REI = 10 / H_m  where H_m is exposure for 18% gray
            # Adjust based on actual pixel level achieved
            # H_m = exposure * (target_npl / actual_npl)
            target_npl = 0.18  # 18% gray
            H_m = exposure_lux_s * (target_npl / max(npl_midgray, 0.01))
            rei_measured = 10.0 / H_m

            # SOS (Standard Output Sensitivity) - based on noise
            # Find patch where SNR = 40:1
            sos_measured = rei_measured  # Default to REI if can't find SNR=40

            for patch in patches:
                coords = patch['coordinates']
                roi = image[coords['y1']:coords['y2'], coords['x1']:coords['x2']]

                if len(roi.shape) == 3:
                    Y_roi = 0.299*roi[:,:,0] + 0.587*roi[:,:,1] + 0.114*roi[:,:,2]
                else:
                    Y_roi = roi

                # Calculate SNR for this patch
                mean_level = np.mean(Y_roi)
                std_level = np.std(Y_roi)

                if std_level > 0:
                    snr = mean_level / std_level

                    # If SNR is close to 40:1, use this for SOS
                    if 35 <= snr <= 45:
                        npl_40 = mean_level / 255.0 if mean_level <= 255 else mean_level
                        H_40 = exposure_lux_s * (npl_40 / target_npl)
                        sos_measured = 10.0 / H_40
                        break

            # Calculate errors vs claimed ISO
            rei_error_pct = ((rei_measured - claimed_iso) / claimed_iso) * 100 if claimed_iso > 0 else 0
            sos_error_pct = ((sos_measured - claimed_iso) / claimed_iso) * 100 if claimed_iso > 0 else 0

            if not is_iq_analysis:
                return float(rei_measured)
            else:
                return {
                    'iso_claimed': int(claimed_iso),
                    'iso_rei_measured': float(rei_measured),
                    'iso_sos_measured': float(sos_measured),
                    'iso_rei_error_percent': float(rei_error_pct),
                    'iso_sos_error_percent': float(sos_error_pct),
                    'exposure_for_midgray_lux_s': float(H_m)
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'iso_rei_measured': 0.0}
            return 0.0
