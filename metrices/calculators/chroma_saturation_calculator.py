"""Chroma Saturation Error Calculator."""

import numpy as np
import cv2
from typing import Any, Optional, Dict, List, Union
from skimage import io, color

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class ChromaSaturationCalculator(MetricCalculator):
    """
    Calculator for Mean_Chroma_Saturation_Error metric.

    Implements chroma saturation calculation:
    - Converts measured RGB to LAB color space
    - Calculates chroma (C* = sqrt(a*^2 + b*^2)) for each patch
    - Compares measured chroma with reference chroma from MCC data
    - Calculates saturation error as (measured - reference) / reference
    - Reports mean saturation error across color patches

    This is an MCC-specific metric that requires MCC reference color data.
    """

    def __init__(self, mcc_data_path: str, **config):
        """
        Initialize Chroma Saturation calculator.

        Args:
            mcc_data_path: Path to MCC reference data (required)
            **config: Additional configuration
        """
        super().__init__(**config)

        import json
        with open(mcc_data_path, 'r') as f:
            self.mcc_data = json.load(f)

    def get_metric_type(self) -> KPIType:
        """Return Mean_Chroma_Saturation_Error metric type."""
        return KPIType.MEAN_CHROMA_SATURATION_ERROR

    def get_description(self) -> str:
        """Return metric description."""
        return "Mean chroma saturation error calculated from MCC patches"

    def is_chart_agnostic(self) -> bool:
        """Chroma saturation is MCC-specific."""
        return False

    def requires_reference_data(self) -> bool:
        """Chroma saturation requires MCC reference data."""
        return True

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  **kwargs) -> Any:
        """
        Calculate Mean_Chroma_Saturation_Error metric.

        Args:
            image: Input image as numpy array
            patches: ROI patches for the image            mode_context: Mode context (not used for chroma saturation)
            is_iq_analysis: If True, return full analysis data
            **kwargs: Additional arguments

        Returns:
            float: Chroma saturation error value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        # Load image
        image = image

        # Normalize to [0, 1] range
        if image.dtype == np.uint16:
            image = image.astype(np.float32) / 65535.0
        elif image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        # Calculate chroma saturation
        result = self._calculate_chroma_saturation(image, patches)

        if not is_iq_analysis:
            # Return scalar value for non-IQ analysis
            # Return mean saturation error across chromatic patches (0-17)
            return float(result['mean_saturation_error_chromatic'])
        else:
            # Return structured data for IQ analysis visualization
            return result

    def _calculate_chroma_saturation(self, image: np.ndarray, patches: List[Dict]) -> Dict[str, Any]:
        """
        Calculate chroma saturation for all patches.

        Chroma (C*) = sqrt(a*^2 + b*^2) in LAB color space
        Saturation error = (measured_chroma - reference_chroma) / reference_chroma

        Following IMATEST standards:
        - Analyzes chromatic patches (0-17) for saturation error
        - Neutral patches (18-23) are tracked separately for white balance assessment

        Args:
            image: Input image (normalized to [0, 1])
            patches: List of patch dictionaries

        Returns:
            Dictionary with chroma saturation metrics
        """
        per_patch_chroma = []
        per_patch_saturation_error = []
        chromatic_saturation_errors = []  # Only chromatic patches (0-17)
        neutral_chroma_values = []

        # Chromatic patch indices (0-17) - colored patches
        chromatic_indices = list(range(0, 18))
        # Neutral patch indices (18-23) - grayscale patches
        neutral_indices = list(range(18, 24))

        for idx, patch in enumerate(patches):
            # Extract patch pixels
            patch_pixels = self._extract_patch_pixels(image, patch)

            if patch_pixels is None or len(patch_pixels) == 0:
                per_patch_chroma.append(0.0)
                per_patch_saturation_error.append(0.0)
                continue

            # Calculate mean RGB values
            mean_rgb = np.mean(patch_pixels, axis=0)

            # Convert to LAB color space
            rgb_pixel = mean_rgb.reshape(1, 1, 3)
            lab_pixel = color.rgb2lab(rgb_pixel)
            L, a, b = lab_pixel[0, 0, :]

            # Calculate chroma: C* = sqrt(a*^2 + b*^2)
            measured_chroma = np.sqrt(a**2 + b**2)
            per_patch_chroma.append(float(measured_chroma))

            # Calculate saturation error if reference data is available
            if 'patches' in self.mcc_data and idx < len(self.mcc_data['patches']):
                ref_patch = self.mcc_data['patches'][idx]
                ref_a = ref_patch.get('a', 0.0)
                ref_b = ref_patch.get('b', 0.0)
                ref_chroma = np.sqrt(ref_a**2 + ref_b**2)

                if ref_chroma > 0:
                    saturation_error = (measured_chroma - ref_chroma) / ref_chroma
                else:
                    saturation_error = 0.0

                per_patch_saturation_error.append(float(saturation_error))

                # Track saturation error for chromatic patches only
                if idx in chromatic_indices:
                    chromatic_saturation_errors.append(float(saturation_error))
            else:
                per_patch_saturation_error.append(0.0)

            # Track neutral patch chroma values
            if idx in neutral_indices:
                neutral_chroma_values.append(float(measured_chroma))

        # Calculate average neutral chroma (should be close to 0 for neutral patches)
        avg_neutral_chroma = float(np.mean(neutral_chroma_values)) if neutral_chroma_values else 0.0

        # Calculate mean saturation error across all patches
        mean_saturation_error_all = float(np.mean(per_patch_saturation_error)) if per_patch_saturation_error else 0.0

        # Calculate mean saturation error for chromatic patches only (IMATEST standard)
        mean_saturation_error_chromatic = float(np.mean(chromatic_saturation_errors)) if chromatic_saturation_errors else 0.0

        return {
            'avg_neutral_chroma': avg_neutral_chroma,
            'per_patch_chroma': per_patch_chroma,
            'per_patch_saturation_error': per_patch_saturation_error,
            'mean_saturation_error': mean_saturation_error_all,  # All patches (for backward compatibility)
            'mean_saturation_error_chromatic': mean_saturation_error_chromatic,  # Chromatic patches only (IMATEST)
            'num_chromatic_patches': len(chromatic_saturation_errors),
        }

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

