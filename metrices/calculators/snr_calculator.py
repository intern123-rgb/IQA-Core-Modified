"""SNR (Signal-to-Noise Ratio) Calculator."""

import numpy as np
import cv2
from typing import Any, Optional, Dict, List, Union
from skimage import io

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class SNRCalculator(MetricCalculator):
    """
    Calculator for SNR_Y (luminance signal-to-noise ratio).

    Implements IMATEST-standard SNR calculation:
    - SNR(dB) = 20 * log10(Signal / Noise)
    - Signal = mean pixel level of patch
    - Noise = standard deviation of pixel level
    - For MCC charts, calculates SNR for 6 neutral/grayscale patches (indices 18-23)

    This follows industry standards (IMATEST, DxO Analyzer) where SNR is measured
    in uniform areas to assess sensor noise characteristics.
    """

    def __init__(self, mcc_data_path: Optional[str] = None, **config):
        """
        Initialize SNR calculator.

        Args:
            mcc_data_path: Path to MCC reference data (optional)
            **config: Additional configuration
        """
        super().__init__(**config)
        self.mcc_data = None

        if mcc_data_path:
            import json
            with open(mcc_data_path, 'r') as f:
                self.mcc_data = json.load(f)

    def get_metric_type(self) -> KPIType:
        """Return SNR_Y metric type."""
        return KPIType.SNR_Y

    def get_description(self) -> str:
        """Return metric description."""
        return "Luminance signal-to-noise ratio calculated from uniform patches"

    def is_chart_agnostic(self) -> bool:
        """SNR can be calculated on any chart with uniform patches."""
        return True

    def requires_reference_data(self) -> bool:
        """SNR calculation may use reference data if available."""
        return False  # Optional, not required

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  **kwargs) -> Any:
        """
        Calculate SNR_Y metric.

        Args:
            image: Input image as numpy array
            patches: ROI patches for the image            mode_context: Mode context (not used for SNR)
            is_iq_analysis: If True, return full analysis data
            **kwargs: Additional arguments

        Returns:
            float: SNR value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        # Normalize to [0, 1] range
        if image.dtype == np.uint16:
            image = image.astype(np.float32) / 65535.0
        elif image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        # Calculate SNR for each patch
        result = self._calculate_snr(image, patches)

        if not is_iq_analysis:
            # Return scalar value for non-IQ analysis
            return float(result['snr_Y'])
        else:
            # Return structured data for IQ analysis visualization
            return {
                'metrics': {
                    'snr': {
                        'average_snr': {
                            'luminance': result['snr_Y'],
                            'red': result['snr_R'],
                            'green': result['snr_G'],
                            'blue': result['snr_B']
                        },
                        'per_patch_snr': result['per_patch_snr_Y'],
                        'per_patch_snr_R': result['per_patch_snr_R'],
                        'per_patch_snr_G': result['per_patch_snr_G'],
                        'per_patch_snr_B': result['per_patch_snr_B']
                    }
                },
                # Also include raw values for backward compatibility
                **result
            }

    def _calculate_snr(self, image: np.ndarray, patches: List[Dict]) -> Dict[str, Any]:
        """
        Calculate SNR following IMATEST methodology.

        For MCC charts: Only uses the 6 neutral/grayscale patches (indices 18-23)
        as per industry standard (IMATEST/DxO).

        SNR(dB) = 20 * log10(Signal / Noise)
        where Signal = mean pixel level, Noise = std deviation

        Args:
            image: Input image (normalized to [0, 1])
            patches: List of patch dictionaries with 'coordinates' or 'corners'

        Returns:
            Dictionary with SNR values for R, G, B, Y channels
        """
        # Determine if this is MCC (24 patches) - use only neutral patches
        is_mcc = len(patches) == 24

        if is_mcc:
            # MCC: Use only the 6 neutral/grayscale patches (indices 18-23)
            # These are: White, Neutral 8, Neutral 6.5, Neutral 5, Neutral 3.5, Black
            neutral_indices = list(range(18, 24))
            patches_to_analyze = [patches[i] for i in neutral_indices]
        else:
            # Non-MCC charts: Use all patches
            patches_to_analyze = patches

        snr_Y_list = []
        snr_R_list = []
        snr_G_list = []
        snr_B_list = []

        for patch in patches_to_analyze:
            # Extract patch pixels
            patch_pixels = self._extract_patch_pixels(image, patch)

            if patch_pixels is None or len(patch_pixels) == 0:
                continue

            # Calculate SNR for each channel
            snr_r = self._calculate_channel_snr(patch_pixels[:, 0])
            snr_g = self._calculate_channel_snr(patch_pixels[:, 1])
            snr_b = self._calculate_channel_snr(patch_pixels[:, 2])

            # Calculate luminance (Rec. 709)
            luminance = 0.2126 * patch_pixels[:, 0] + 0.7152 * patch_pixels[:, 1] + 0.0722 * patch_pixels[:, 2]
            snr_y = self._calculate_channel_snr(luminance)

            snr_R_list.append(snr_r)
            snr_G_list.append(snr_g)
            snr_B_list.append(snr_b)
            snr_Y_list.append(snr_y)

        # Calculate average SNR across all analyzed patches
        return {
            'snr_R': float(np.mean(snr_R_list)) if snr_R_list else 0.0,
            'snr_G': float(np.mean(snr_G_list)) if snr_G_list else 0.0,
            'snr_B': float(np.mean(snr_B_list)) if snr_B_list else 0.0,
            'snr_Y': float(np.mean(snr_Y_list)) if snr_Y_list else 0.0,
            'per_patch_snr_R': [float(x) for x in snr_R_list],
            'per_patch_snr_G': [float(x) for x in snr_G_list],
            'per_patch_snr_B': [float(x) for x in snr_B_list],
            'per_patch_snr_Y': [float(x) for x in snr_Y_list],
        }

    def _calculate_channel_snr(self, channel_data: np.ndarray) -> float:
        """
        Calculate SNR for a single channel.

        SNR(dB) = 20 * log10(Signal / Noise)
        where Signal = mean, Noise = std deviation

        Args:
            channel_data: 1D array of pixel values for a channel

        Returns:
            SNR in dB
        """
        signal = np.mean(channel_data)
        noise = np.std(channel_data)

        if noise == 0 or signal == 0:
            return 0.0

        snr_db = 20 * np.log10(signal / noise)
        return float(snr_db)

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
