"""Exposure Error Calculator."""

import numpy as np
import cv2
from typing import Any, Optional, Dict, List, Union
from skimage import io
from scipy.optimize import curve_fit

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class ExposureErrorCalculator(MetricCalculator):
    """
    Calculator for Mean_Exposure_Error metric.

    Implements IMATEST-standard exposure error calculation:
    - Uses the 6 neutral/grayscale patches (indices 18-23) from MCC
    - Fits a gamma curve: Output = Input^gamma
    - Calculates exposure error in f-stops from the fitted curve
    - Exposure error = log2(measured_luminance / reference_luminance)

    This is an MCC-specific metric that requires MCC reference color data.
    """

    def __init__(self, mcc_data_path: str, **config):
        """
        Initialize Exposure Error calculator.

        Args:
            mcc_data_path: Path to MCC reference data (required)
            **config: Additional configuration
        """
        super().__init__(**config)

        import json
        with open(mcc_data_path, 'r') as f:
            self.mcc_data = json.load(f)

    def get_metric_type(self) -> KPIType:
        """Return Mean_Exposure_Error metric type."""
        return KPIType.MEAN_EXPOSURE_ERROR

    def get_description(self) -> str:
        """Return metric description."""
        return "Mean exposure error calculated from MCC patches"

    def is_chart_agnostic(self) -> bool:
        """Exposure error is MCC-specific."""
        return False

    def requires_reference_data(self) -> bool:
        """Exposure error requires MCC reference data."""
        return True

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  **kwargs) -> Any:
        """
        Calculate Mean_Exposure_Error metric.

        Args:
            image: Input image as numpy array
            patches: ROI patches for the image            mode_context: Mode context (not used for exposure error)
            is_iq_analysis: If True, return full analysis data
            **kwargs: Additional arguments

        Returns:
            float: Exposure error value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        # Load image
        image = image

        # Normalize to [0, 1] range
        if image.dtype == np.uint16:
            image = image.astype(np.float32) / 65535.0
        elif image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        # Calculate exposure error
        result = self._calculate_exposure_error(image, patches)

        if not is_iq_analysis:
            # Return scalar value for non-IQ analysis
            return abs(float(result['exposure']))
        else:
            # Return structured data for IQ analysis visualization
            return {
                'metrics': {
                    'exposure_error': {
                        'exposure_error': abs(float(result['exposure'])),
                        'gamma': result['gamma'],
                        'r_squared': result['r_squared'],
                        'per_patch_exposure': result['per_patch_exposure'],
                        'per_patch_exposure_R': result['per_patch_exposure_R'],
                        'per_patch_exposure_G': result['per_patch_exposure_G'],
                        'per_patch_exposure_B': result['per_patch_exposure_B']
                    }
                },
                # Also include raw values for backward compatibility
                **result
            }

    def _calculate_exposure_error(self, image: np.ndarray, patches: List[Dict]) -> Dict[str, Any]:
        """
        Calculate exposure error using neutral patches.

        Uses the 6 neutral/grayscale patches (indices 18-23) to:
        1. Extract measured luminance values
        2. Get reference luminance values from MCC data
        3. Calculate exposure error in f-stops

        Args:
            image: Input image (normalized to [0, 1])
            patches: List of patch dictionaries

        Returns:
            Dictionary with exposure error and gamma values
        """
        # Use only the 6 neutral/grayscale patches (indices 18-23)
        neutral_indices = list(range(18, 24))

        measured_luminances = []
        reference_luminances = []
        exposure_errors_R = []
        exposure_errors_G = []
        exposure_errors_B = []

        for idx in neutral_indices:
            if idx >= len(patches):
                continue

            patch = patches[idx]

            # Extract patch pixels
            patch_pixels = self._extract_patch_pixels(image, patch)

            if patch_pixels is None or len(patch_pixels) == 0:
                continue

            # Calculate mean RGB values
            mean_r = np.mean(patch_pixels[:, 0])
            mean_g = np.mean(patch_pixels[:, 1])
            mean_b = np.mean(patch_pixels[:, 2])

            # Calculate luminance (Rec. 709)
            measured_lum = 0.2126 * mean_r + 0.7152 * mean_g + 0.0722 * mean_b

            # Get reference luminance from MCC data
            # MCC data should have 'L' (lightness) values for each patch
            if 'patches' in self.mcc_data and idx < len(self.mcc_data['patches']):
                ref_patch = self.mcc_data['patches'][idx]
                # Convert L* (lightness) to luminance
                # CIE L*a*b* formula: L* = 116 * f(Y/Yn) - 16
                # where f(t) = t^(1/3) for t > (6/29)^3, else (1/3)·(29/6)²·t + 4/29
                #
                # Simplified inverse (assumes Yn=1.0 normalized reference white):
                # Y = ((L* + 16) / 116)^3
                #
                # Note: This simplified form is accurate for typical MCC patches (L* > 8).
                # For very dark patches (L* < 8), the full piecewise inverse should be used.
                L_star = ref_patch.get('L', 50.0)
                ref_lum = ((L_star + 16) / 116) ** 3

                measured_luminances.append(measured_lum)
                reference_luminances.append(ref_lum)

                # Calculate per-channel exposure errors (in f-stops)
                # Exposure error = log2(measured / reference)
                if ref_lum > 0:
                    exp_err_r = np.log2(mean_r / ref_lum) if mean_r > 0 else 0.0
                    exp_err_g = np.log2(mean_g / ref_lum) if mean_g > 0 else 0.0
                    exp_err_b = np.log2(mean_b / ref_lum) if mean_b > 0 else 0.0
                else:
                    exp_err_r = exp_err_g = exp_err_b = 0.0

                exposure_errors_R.append(float(exp_err_r))
                exposure_errors_G.append(float(exp_err_g))
                exposure_errors_B.append(float(exp_err_b))

        # Calculate overall exposure error
        if len(measured_luminances) > 0 and len(reference_luminances) > 0:
            # Fit gamma curve to neutral patches
            gamma, r_squared = self._fit_gamma_curve(reference_luminances, measured_luminances)

            # Calculate mean exposure error
            exposure_errors = [np.log2(m / r) if r > 0 and m > 0 else 0.0
                             for m, r in zip(measured_luminances, reference_luminances)]
            mean_exposure_error = float(np.mean(exposure_errors))
        else:
            gamma = 1.0
            r_squared = 0.0
            mean_exposure_error = 0.0
            exposure_errors = []

        return {
            'exposure': mean_exposure_error,
            'gamma': float(gamma),
            'r_squared': float(r_squared),
            'per_patch_exposure': exposure_errors,
            'per_patch_exposure_R': exposure_errors_R,
            'per_patch_exposure_G': exposure_errors_G,
            'per_patch_exposure_B': exposure_errors_B,
        }

    def _fit_gamma_curve(self, reference: List[float], measured: List[float]) -> tuple:
        """
        Fit a gamma curve to the measured vs reference luminance data.

        Gamma curve: Output = Input^gamma

        Args:
            reference: Reference luminance values
            measured: Measured luminance values

        Returns:
            Tuple of (gamma, r_squared) values
        """
        try:
            # Convert to numpy arrays
            ref_arr = np.array(reference)
            meas_arr = np.array(measured)

            # Filter out zero values
            valid_mask = (ref_arr > 0) & (meas_arr > 0)
            ref_arr = ref_arr[valid_mask]
            meas_arr = meas_arr[valid_mask]

            if len(ref_arr) < 2:
                return 1.0, 0.0

            # Fit gamma curve: y = x^gamma
            # Using log-log space: log(y) = gamma * log(x)
            log_ref = np.log(ref_arr)
            log_meas = np.log(meas_arr)

            # Linear fit in log-log space
            gamma, _ = np.polyfit(log_ref, log_meas, 1)

            # Calculate R² (coefficient of determination)
            correlation_matrix = np.corrcoef(log_ref, log_meas)
            r_squared = correlation_matrix[0, 1] ** 2

            return float(gamma), float(r_squared)
        except Exception:
            return 1.0, 0.0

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
