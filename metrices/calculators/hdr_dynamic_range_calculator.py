"""HDR Dynamic Range Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class HDRDynamicRangeCalculator(MetricCalculator):
    """
    Calculator for HDR Dynamic Range metrics per ITU-R BT.2100.

    Features:
    - RGB to ICtCp color space conversion
    - SMPTE ST 2084 (PQ) OETF/EOTF
    - Dynamic Range in stops
    - Tone mapping quality assessment
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.HDR_DYNAMIC_RANGE}

    def get_metric_type(self) -> KPIType:
        return KPIType.HDR_DYNAMIC_RANGE

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "HDR Dynamic Range (ICtCp) and Tone Mapping Quality"

    def is_chart_agnostic(self) -> bool:
        return False  # Needs step chart or high dynamic range scene

    def requires_reference_data(self) -> bool:
        return False

    def _pq_eotf(self, N: np.ndarray) -> np.ndarray:
        """
        SMPTE ST 2084 (PQ) EOTF: Non-linear signal -> Linear Light (0-1).
        N: Normalized signal value [0, 1]
        Returns: Linear light value [0, 1] (where 1 = 10,000 nits)
        """
        # Constants
        m1 = 2610.0 / 4096.0 / 4.0
        m2 = 2523.0 / 4096.0 * 128.0
        c1 = 3424.0 / 4096.0
        c2 = 2413.0 / 4096.0 * 32.0
        c3 = 2392.0 / 4096.0 * 32.0

        Np = np.power(N, 1.0/m2)
        num = np.maximum(Np - c1, 0.0)
        den = c2 - c3 * Np
        L = np.power(num / den, 1.0/m1)
        return L

    def _pq_oetf(self, L: np.ndarray) -> np.ndarray:
        """
        SMPTE ST 2084 (PQ) OETF: Linear Light -> Non-linear signal.
        L: Linear light value [0, 1] (where 1 = 10,000 nits)
        Returns: Normalized signal value [0, 1]
        """
        # Constants
        m1 = 2610.0 / 4096.0 / 4.0
        m2 = 2523.0 / 4096.0 * 128.0
        c1 = 3424.0 / 4096.0
        c2 = 2413.0 / 4096.0 * 32.0
        c3 = 2392.0 / 4096.0 * 32.0

        Lm = np.power(L, m1)
        num = c1 + c2 * Lm
        den = 1.0 + c3 * Lm
        N = np.power(num / den, m2)
        return N

    def _rgb_to_ictcp(self, rgb: np.ndarray) -> np.ndarray:
        """
        Convert Linear RGB (Rec.2100) to ICtCp.
        Steps:
        1. RGB -> LMS
        2. LMS -> LMS' (PQ)
        3. LMS' -> ICtCp
        """
        # 1. RGB to LMS (Rec.2100)
        # M1 matrix
        M1 = np.array([
            [0.412109, 0.523926, 0.063965],
            [0.166748, 0.720459, 0.112793],
            [0.024170, 0.075440, 0.900391]
        ])

        # Reshape for matrix multiplication
        h, w, c = rgb.shape
        rgb_flat = rgb.reshape(-1, 3).T
        lms = M1 @ rgb_flat

        # 2. Apply PQ OETF to LMS
        lms_pq = self._pq_oetf(lms)

        # 3. LMS' to ICtCp
        # M2 matrix
        M2 = np.array([
            [0.5, 0.5, 0.0],
            [1.613769, -3.323486, 1.709717],
            [4.378174, -4.245605, -0.132568]
        ])

        ictcp_flat = M2 @ lms_pq
        ictcp = ictcp_flat.T.reshape(h, w, 3)
        return ictcp

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.HDR_DYNAMIC_RANGE,
                  input_transfer: str = 'linear',  # 'linear', 'pq', 'srgb'
                  peak_luminance: float = 1000.0,  # nits, used if input is 0-1 linear
                  **kwargs) -> Any:
        """
        Calculate HDR Dynamic Range.

        Args:
            image: Input image
            input_transfer: Transfer function of input ('linear', 'pq', 'srgb')
            peak_luminance: Peak luminance in nits corresponding to value 1.0 (for linear input)
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            # Ensure float
            if image.dtype != np.float32 and image.dtype != np.float64:
                img_float = image.astype(float)
                if image.dtype == np.uint8:
                    img_float /= 255.0
                elif image.dtype == np.uint16:
                    img_float /= 65535.0
            else:
                img_float = image.copy()

            # Linearize to nits (0-10000 scale normalized to 0-1 for PQ)
            if input_transfer == 'srgb':
                # Simple sRGB linearization
                mask = img_float <= 0.04045
                img_float[mask] /= 12.92
                img_float[~mask] = ((img_float[~mask] + 0.055) / 1.055) ** 2.4
                # Assume sRGB max is 100 nits (standard SDR)
                linear_light = img_float * (100.0 / 10000.0)
            elif input_transfer == 'pq':
                linear_light = self._pq_eotf(img_float)
            else: # linear
                # Normalize to 10,000 nits range
                linear_light = img_float * (peak_luminance / 10000.0)

            # Convert to ICtCp for analysis
            ictcp = self._rgb_to_ictcp(linear_light)

            # Intensity channel (I) represents perceptual luminance
            I = ictcp[:,:,0]

            # Calculate Dynamic Range on Linear Light (Luminance)
            # Using Y from RGB (approximate) or just max/min of linear light
            # Rec.2100 Y = 0.2627R + 0.6780G + 0.0593B
            Y = 0.2627*linear_light[:,:,0] + 0.6780*linear_light[:,:,1] + 0.0593*linear_light[:,:,2]

            max_nits = np.max(Y) * 10000.0
            min_nits = np.min(Y) * 10000.0

            if min_nits <= 0:
                min_nits = 0.0001  # Floor to avoid log(0)

            dr_stops = np.log2(max_nits / min_nits)

            # Tone Mapping Quality (Contrast in I channel)
            # Standard deviation of I channel as a proxy for contrast/information content
            tm_quality = np.std(I) * 2.0 # Scale factor
            tm_quality = min(1.0, max(0.0, tm_quality))

            # Color Volume (Gamut coverage approx)
            Ct = ictcp[:,:,1]
            Cp = ictcp[:,:,2]
            chroma = np.sqrt(Ct**2 + Cp**2)
            max_chroma = np.max(chroma)

            if not is_iq_analysis:
                return float(dr_stops)
            else:
                return {
                    'hdr_dynamic_range_stops': float(dr_stops),
                    'peak_luminance_nits': float(max_nits),
                    'black_level_nits': float(min_nits),
                    'tone_mapping_quality': float(tm_quality),
                    'color_volume_ictcp': {
                        'max_chroma': float(max_chroma),
                        'avg_chroma': float(np.mean(chroma))
                    }
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'hdr_dynamic_range_stops': 0.0}
            return 0.0
