"""White Balance Error Calculator."""

import numpy as np
import cv2
from typing import Any, Optional, Dict, List, Union
from skimage import io, color

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class WhiteBalanceErrorCalculator(MetricCalculator):
    """
    Calculator for Mean_White_Balance_Error metric.

    Implements white balance error calculation:
    - Uses the 6 neutral/grayscale patches (indices 18-23) from MCC
    - Measures deviation from neutral gray (a* = 0, b* = 0 in LAB space)
    - Calculates white balance error as the mean deviation from neutral
    - Also calculates Delta E 2000 color difference for all patches

    This is an MCC-specific metric that requires MCC reference color data.
    """

    def __init__(self, mcc_data_path: str, **config):
        """
        Initialize White Balance Error calculator.

        Args:
            mcc_data_path: Path to MCC reference data (required)
            **config: Additional configuration
        """
        super().__init__(**config)

        import json
        with open(mcc_data_path, 'r') as f:
            self.mcc_data = json.load(f)

    def get_metric_type(self) -> KPIType:
        """Return Mean_White_Balance_Error metric type."""
        return KPIType.MEAN_WHITE_BALANCE_ERROR

    def get_description(self) -> str:
        """Return metric description."""
        return "Mean white balance error calculated from MCC patches"

    def is_chart_agnostic(self) -> bool:
        """White balance error is MCC-specific."""
        return False

    def requires_reference_data(self) -> bool:
        """White balance error requires MCC reference data."""
        return True

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  **kwargs) -> Any:
        """
        Calculate Mean_White_Balance_Error metric.

        Args:
            image: Input image as numpy array
            patches: ROI patches for the image            mode_context: Mode context (not used for white balance error)
            is_iq_analysis: If True, return full analysis data
            **kwargs: Additional arguments

        Returns:
            float: White balance error value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        # Load image
        image = image

        # Normalize to [0, 1] range
        if image.dtype == np.uint16:
            image = image.astype(np.float32) / 65535.0
        elif image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        # Calculate white balance error
        result = self._calculate_white_balance_error(image, patches)

        if not is_iq_analysis:
            # Return scalar value for non-IQ analysis
            return float(result['White Balance Error Mean'])
        else:
            # Return structured data for IQ analysis visualization
            return {
                'metrics': {
                    'white_balance': {
                        'wb_error_lab': result['White Balance Error Mean'],
                        'per_patch_wb': result['per_patch_wb'],
                        'per_patch_deltaE00': result['per_patch_deltaE00'],
                        'delta_e00_mean': result['Delta E00 Mean'],
                        'delta_e00_max': result['Delta E00 Max']
                    }
                },
                # Also include raw values for backward compatibility
                **result
            }

    def _calculate_white_balance_error(self, image: np.ndarray, patches: List[Dict]) -> Dict[str, Any]:
        """
        Calculate white balance error using neutral patches.

        Uses the 6 neutral/grayscale patches (indices 18-23) to measure
        deviation from neutral gray in LAB color space.

        Args:
            image: Input image (normalized to [0, 1])
            patches: List of patch dictionaries

        Returns:
            Dictionary with white balance error values
        """
        # Use only the 6 neutral/grayscale patches (indices 18-23)
        neutral_indices = list(range(18, 24))

        wb_errors = []
        deltaE00_values = []

        for idx, patch in enumerate(patches):
            # Extract patch pixels
            patch_pixels = self._extract_patch_pixels(image, patch)

            if patch_pixels is None or len(patch_pixels) == 0:
                wb_errors.append(0.0)
                deltaE00_values.append(0.0)
                continue

            # Calculate mean RGB values
            mean_rgb = np.mean(patch_pixels, axis=0)

            # Convert to LAB color space
            # Reshape to (1, 1, 3) for color conversion
            rgb_pixel = mean_rgb.reshape(1, 1, 3)
            lab_pixel = color.rgb2lab(rgb_pixel)
            L, a, b = lab_pixel[0, 0, :]

            # For neutral patches, calculate deviation from neutral (a=0, b=0)
            if idx in neutral_indices:
                # White balance error = sqrt(a^2 + b^2)
                wb_error = np.sqrt(a**2 + b**2)
                wb_errors.append(float(wb_error))

            # Calculate Delta E 2000 if reference data is available
            if 'patches' in self.mcc_data and idx < len(self.mcc_data['patches']):
                ref_patch = self.mcc_data['patches'][idx]
                ref_L = ref_patch.get('L', L)
                ref_a = ref_patch.get('a', 0.0)
                ref_b = ref_patch.get('b', 0.0)

                # Calculate Delta E 2000
                deltaE = self._calculate_delta_e00(L, a, b, ref_L, ref_a, ref_b)
                deltaE00_values.append(float(deltaE))
            else:
                deltaE00_values.append(0.0)

        # Calculate mean white balance error (only from neutral patches)
        mean_wb_error = float(np.mean(wb_errors)) if wb_errors else 0.0

        # Calculate Delta E statistics
        mean_deltaE00 = float(np.mean(deltaE00_values)) if deltaE00_values else 0.0
        max_deltaE00 = float(np.max(deltaE00_values)) if deltaE00_values else 0.0

        return {
            'White Balance Error Mean': mean_wb_error,
            'per_patch_wb': wb_errors,
            'per_patch_deltaE00': deltaE00_values,
            'Delta E00 Mean': mean_deltaE00,
            'Delta E00 Max': max_deltaE00,
        }

    def _calculate_delta_e00(self, L1: float, a1: float, b1: float,
                            L2: float, a2: float, b2: float) -> float:
        """
        Calculate CIEDE2000 color difference between two LAB colors.

        This is a direct implementation of the CIEDE2000 formula to ensure
        accurate white balance error measurement per ISO 17321 standards.
        Parametric factors kL, kC, kH are set to 1.0 (default standard).

        Args:
            L1, a1, b1: LAB values of first color (Measured)
            L2, a2, b2: LAB values of second color (Reference)

        Returns:
            float: The Delta E 2000 difference

        References:
            Sharma, G., Wu, W., Dalal, E. N., "The CIEDE2000 Color-Difference Formula",
            Color Research and Application, vol. 30, no. 1, pp. 21-30, Feb. 2005.
        """
        import math

        kL = 1.0
        kC = 1.0
        kH = 1.0

        # 1. Calculate C_prime, h_prime
        C1 = math.sqrt(a1**2 + b1**2)
        C2 = math.sqrt(a2**2 + b2**2)
        C_bar = (C1 + C2) / 2.0

        G = 0.5 * (1.0 - math.sqrt(C_bar**7 / (C_bar**7 + 25**7)))

        a1_prime = (1.0 + G) * a1
        a2_prime = (1.0 + G) * a2

        C1_prime = math.sqrt(a1_prime**2 + b1**2)
        C2_prime = math.sqrt(a2_prime**2 + b2**2)

        # Compute hue angles
        h1_prime = math.degrees(math.atan2(b1, a1_prime))
        if h1_prime < 0:
            h1_prime += 360.0

        h2_prime = math.degrees(math.atan2(b2, a2_prime))
        if h2_prime < 0:
            h2_prime += 360.0

        # 2. Calculate delta_L_prime, delta_C_prime, delta_H_prime
        delta_L_prime = L2 - L1
        delta_C_prime = C2_prime - C1_prime

        # Calculate h_prime difference with wrap-around handling
        if (C1_prime * C2_prime) == 0:
            delta_h_prime = 0.0
        else:
            diff = h2_prime - h1_prime
            if abs(diff) <= 180:
                delta_h_prime = diff
            elif diff > 180:
                delta_h_prime = diff - 360
            else:  # diff < -180
                delta_h_prime = diff + 360

        delta_H_prime = 2.0 * math.sqrt(C1_prime * C2_prime) * math.sin(math.radians(delta_h_prime) / 2.0)

        # 3. Calculate CIEDE2000 Terms (SL, SC, SH, RT)
        L_bar_prime = (L1 + L2) / 2.0
        C_bar_prime = (C1_prime + C2_prime) / 2.0

        # Calculate h_bar_prime
        if (C1_prime * C2_prime) == 0:
            h_bar_prime = h1_prime + h2_prime
        else:
            diff = abs(h1_prime - h2_prime)
            if diff <= 180:
                h_bar_prime = (h1_prime + h2_prime) / 2.0
            elif (h1_prime + h2_prime) < 360:
                h_bar_prime = (h1_prime + h2_prime + 360) / 2.0
            else:
                h_bar_prime = (h1_prime + h2_prime - 360) / 2.0

        T = 1.0 - 0.17 * math.cos(math.radians(h_bar_prime - 30)) + \
            0.24 * math.cos(math.radians(2 * h_bar_prime)) + \
            0.32 * math.cos(math.radians(3 * h_bar_prime + 6)) - \
            0.20 * math.cos(math.radians(4 * h_bar_prime - 63))

        delta_theta = 30.0 * math.exp(-((h_bar_prime - 275.0) / 25.0)**2)
        RC = 2.0 * math.sqrt(C_bar_prime**7 / (C_bar_prime**7 + 25**7))
        SL = 1.0 + (0.015 * (L_bar_prime - 50)**2) / math.sqrt(20 + (L_bar_prime - 50)**2)
        SC = 1.0 + 0.045 * C_bar_prime
        SH = 1.0 + 0.015 * C_bar_prime * T
        RT = -math.sin(math.radians(2 * delta_theta)) * RC

        # 4. Final Calculation
        de00 = math.sqrt(
            (delta_L_prime / (kL * SL))**2 +
            (delta_C_prime / (kC * SC))**2 +
            (delta_H_prime / (kH * SH))**2 +
            RT * (delta_C_prime / (kC * SC)) * (delta_H_prime / (kH * SH))
        )

        return de00

    def _extract_patch_pixels(self, image: np.ndarray, patch: Dict) -> Optional[np.ndarray]:
        """
        Extract pixels from a patch using either corners (quadrilateral) or coordinates (rectangle).

        Args:
            image: Input image
            patch: Patch dictionary with 'corners' or 'coordinates'

        Returns:
            Array of pixels (N, 3) for color images
        """
        if 'corners' in patch and patch['corners'] is not None:
            # Use quadrilateral mask extraction
            corners = np.array(patch['corners'], dtype=np.int32)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [corners], 255)
            pixels = image[mask == 255]
            return pixels
        elif 'coordinates' in patch:
            # Use rectangular crop
            coords = patch['coordinates']
            x1, y1 = coords['x1'], coords['y1']
            x2, y2 = coords['x2'], coords['y2']
            roi = image[y1:y2, x1:x2]
            pixels = roi.reshape(-1, 3) if len(roi.shape) == 3 else roi.reshape(-1, 1)
            return pixels
        else:
            return None
