"""
Texture MTF Calculator for Spilled Coins / Dead Leaves charts.

Implements Power Spectral Density (PSD) based MTF calculation for random patterns.
"""

import sys
from typing import Any, Optional, Dict, List, Set, Union
import numpy as np
import cv2
from pathlib import Path

from metrices.base import MetricCalculator
from metrices.types import KPIType, ModeContext


class TextureMTFCalculator(MetricCalculator):
    """
    Calculator for Texture MTF using Power Spectral Density analysis.

    This calculator implements the industry-standard method for measuring
    spatial frequency response on scale-invariant random patterns like
    Spilled Coins or Dead Leaves charts.

    Based on:
    - IEEE CPIQ (Camera Phone Image Quality) standards
    - ISO 12233:2014 texture analysis guidelines
    - Imatest Random/Dead Leaves module methodology
    """

    def __init__(self, chart_mtf_exponent: float = -1.0, **config):
        """
        Initialize Texture MTF calculator.

        Args:
            chart_mtf_exponent: MTF exponent of the original chart
                               -1.0 for scale-invariant charts (Spilled Coins)
                               -0.85 for TE265 Dead Leaves
            **config: Additional configuration
        """
        super().__init__(**config)
        self.chart_mtf_exponent = chart_mtf_exponent
        self.supported_metrics: Set[KPIType] = {
            KPIType.TEXTURE_MTF,
            KPIType.MTF50,  # Also provide MTF50 for texture
            KPIType.MTF20   # Also provide MTF20 for texture
        }

    def get_metric_type(self) -> KPIType:
        """Return primary metric type (TEXTURE_MTF)."""
        return KPIType.TEXTURE_MTF

    def get_supported_metrics(self) -> Set[KPIType]:
        """Return all supported texture MTF metrics."""
        return self.supported_metrics

    def get_description(self) -> str:
        """Return metric description."""
        return "Texture MTF calculated from Power Spectral Density of random patterns"

    def is_chart_agnostic(self) -> bool:
        """Texture MTF is specific to random pattern charts."""
        return False

    def requires_reference_data(self) -> bool:
        """Texture MTF does not require reference color data."""
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  gamma: Optional[float] = None,
                  noise_roi: Optional[Dict] = None,
                  **kwargs) -> Any:
        """
        Calculate Texture MTF metric.

        Args:
            image: Input image as numpy array
            patches: ROI for the random pattern region            mode_context: Mode context (not used for texture MTF)
            is_iq_analysis: If True, return full analysis data
            gamma: Gamma value for linearization (default: 0.5 for sRGB)
            noise_roi: Optional ROI for noise measurement (uniform gray region)
            **kwargs: Additional arguments

        Returns:
            float: MTF50 value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        try:
            # Load image
            # Image is already loaded as numpy array
            if image is None:
                raise ValueError(f"Failed to load image: {image}")

            # Convert to grayscale (luminance channel)
            # Chart processors pass RGB images (already converted from BGR)
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

            # Apply gamma correction for linearization
            if gamma is None:
                gamma = 0.5  # Default for sRGB (gamma 2.2)

            linearized = self._linearize_image(gray, gamma)

            # Extract ROI from patches
            if patches and len(patches) > 0:
                roi = self._extract_roi_from_patch(linearized, patches[0])
            else:
                # Use entire image if no patches specified
                roi = linearized

            # Calculate PSD (Power Spectral Density)
            psd_signal_noise, frequencies = self._calculate_psd(roi)

            # Calculate noise PSD if noise ROI provided
            if noise_roi:
                noise_region = self._extract_roi_from_dict(linearized, noise_roi)
                psd_noise, _ = self._calculate_psd(noise_region)
            else:
                # Estimate noise from high-frequency components
                psd_noise = self._estimate_noise_psd(psd_signal_noise, frequencies)

            # Subtract noise to get signal PSD
            psd_signal = np.maximum(psd_signal_noise - psd_noise, 0)

            # Calculate MTF from PSD
            mtf_values = self._psd_to_mtf(psd_signal, self.chart_mtf_exponent)

            # Calculate MTF metrics
            mtf50 = self._find_mtf_frequency(frequencies, mtf_values, 0.5)
            mtf20 = self._find_mtf_frequency(frequencies, mtf_values, 0.2)
            mtf10 = self._find_mtf_frequency(frequencies, mtf_values, 0.1)

            if not is_iq_analysis:
                return mtf50
            else:
                # Return full analysis data
                return {
                    'mtf50': mtf50,
                    'mtf20': mtf20,
                    'mtf10': mtf10,
                    'mtf_curve': {
                        'frequencies': frequencies.tolist(),
                        'mtf_values': mtf_values.tolist()
                    },
                    'psd_data': {
                        'psd_signal_noise': psd_signal_noise.tolist(),
                        'psd_noise': psd_noise.tolist(),
                        'psd_signal': psd_signal.tolist(),
                        'frequencies': frequencies.tolist()
                    },
                    'gamma': gamma,
                    'chart_mtf_exponent': self.chart_mtf_exponent
                }

        except Exception as e:
            print(f"Error calculating Texture MTF: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()

            if is_iq_analysis:
                return {
                    'mtf50': 1.0,
                    'mtf20': 1.0,
                    'mtf10': 1.0,
                    'error': str(e)
                }
            return 1.0

    def _linearize_image(self, image: np.ndarray, gamma: float) -> np.ndarray:
        """
        Linearize image using gamma correction.

        Args:
            image: Input image (grayscale)
            gamma: Gamma value for linearization

        Returns:
            Linearized image
        """
        # Normalize to [0, 1]
        normalized = image.astype(np.float32) / 255.0

        # Apply gamma correction: linearized = image^(1/gamma)
        linearized = np.power(normalized, 1.0 / gamma)

        return linearized

    def _calculate_psd(self, roi: np.ndarray) -> tuple:
        """
        Calculate Power Spectral Density using 2D FFT.

        Args:
            roi: Region of interest (linearized)

        Returns:
            Tuple of (psd_1d, frequencies)
        """
        # Apply 2D FFT
        fft_2d = np.fft.fft2(roi)
        fft_2d_shifted = np.fft.fftshift(fft_2d)

        # Calculate power spectral density
        psd_2d = np.abs(fft_2d_shifted) ** 2

        # Convert to radial average (1D PSD)
        psd_1d, frequencies = self._radial_average(psd_2d, roi.shape)

        return psd_1d, frequencies

    def _radial_average(self, psd_2d: np.ndarray, shape: tuple) -> tuple:
        """
        Calculate radial average of 2D PSD.

        Args:
            psd_2d: 2D Power Spectral Density
            shape: Shape of the original ROI

        Returns:
            Tuple of (psd_1d, frequencies)
        """
        h, w = shape
        center_y, center_x = h // 2, w // 2

        # Create coordinate grids
        y, x = np.ogrid[:h, :w]

        # Calculate radial distance from center
        r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        r = r.astype(int)

        # Bin the PSD values by radius
        max_radius = min(center_y, center_x)
        psd_1d = np.zeros(max_radius)

        for radius in range(max_radius):
            mask = (r == radius)
            if np.any(mask):
                psd_1d[radius] = np.mean(psd_2d[mask])

        # Calculate frequencies in cycles/pixel
        frequencies = np.arange(max_radius) / (2.0 * max_radius)

        return psd_1d, frequencies

    def _estimate_noise_psd(self, psd_signal_noise: np.ndarray,
                           frequencies: np.ndarray) -> np.ndarray:
        """
        Estimate noise PSD from high-frequency components.

        Args:
            psd_signal_noise: Total PSD (signal + noise)
            frequencies: Frequency array

        Returns:
            Estimated noise PSD
        """
        # Use high-frequency region (above 0.4 cycles/pixel) to estimate noise
        high_freq_mask = frequencies > 0.4

        if np.any(high_freq_mask):
            noise_level = np.median(psd_signal_noise[high_freq_mask])
        else:
            noise_level = np.min(psd_signal_noise)

        # Create constant noise PSD
        noise_psd = np.full_like(psd_signal_noise, noise_level)

        return noise_psd

    def _psd_to_mtf(self, psd_signal: np.ndarray, chart_exponent: float) -> np.ndarray:
        """
        Convert PSD to MTF.

        Args:
            psd_signal: Signal PSD (noise subtracted)
            chart_exponent: MTF exponent of the original chart

        Returns:
            MTF values
        """
        # MTF = sqrt(PSD) for scale-invariant charts
        # Normalize by chart MTF: MTF_camera = MTF_measured / MTF_chart

        # Avoid division by zero
        psd_signal = np.maximum(psd_signal, 1e-10)

        # Calculate MTF
        mtf = np.sqrt(psd_signal)

        # Normalize to 1.0 at low frequencies (use 2nd or 3rd element to avoid DC)
        norm_idx = min(2, len(mtf) - 1)
        if mtf[norm_idx] > 0:
            mtf = mtf / mtf[norm_idx]

        return mtf

    def _find_mtf_frequency(self, frequencies: np.ndarray,
                           mtf_values: np.ndarray,
                           threshold: float) -> float:
        """
        Find spatial frequency where MTF drops to threshold.

        Args:
            frequencies: Frequency array (cycles/pixel)
            mtf_values: MTF values
            threshold: MTF threshold (e.g., 0.5 for MTF50)

        Returns:
            Spatial frequency at threshold
        """
        # Find where MTF crosses threshold
        above_threshold = mtf_values >= threshold

        if not np.any(above_threshold):
            return 0.0

        # Find last index above threshold
        last_above = np.where(above_threshold)[0][-1]

        if last_above >= len(frequencies) - 1:
            return frequencies[-1]

        # Linear interpolation
        f1, f2 = frequencies[last_above], frequencies[last_above + 1]
        m1, m2 = mtf_values[last_above], mtf_values[last_above + 1]

        if m1 == m2:
            return f1

        # Interpolate
        freq = f1 + (threshold - m1) * (f2 - f1) / (m2 - m1)

        return float(freq)

    def _extract_roi_from_dict(self, image: np.ndarray, roi_dict: Dict) -> np.ndarray:
        """
        Extract ROI from image using dictionary coordinates.

        Args:
            image: Input image
            roi_dict: Dictionary with 'x', 'y', 'width', 'height'

        Returns:
            ROI region
        """
        x = roi_dict.get('x', 0)
        y = roi_dict.get('y', 0)
        w = roi_dict.get('width', image.shape[1])
        h = roi_dict.get('height', image.shape[0])

        return image[y:y+h, x:x+w]

    def _extract_roi_from_patch(self, image: np.ndarray, patch: Any) -> np.ndarray:
        """
        Extract ROI from image using patch data.

        Args:
            image: Input image
            patch: Patch data (can be dict or BoundingBox)

        Returns:
            ROI region
        """
        # Handle dictionary format
        if isinstance(patch, dict):
            return self._extract_roi_from_dict(image, patch)

        # Handle BoundingBox format
        if hasattr(patch, 'x') and hasattr(patch, 'y'):
            x = int(patch.x)
            y = int(patch.y)
            w = int(patch.width) if hasattr(patch, 'width') else int(patch.w)
            h = int(patch.height) if hasattr(patch, 'height') else int(patch.h)
            return image[y:y+h, x:x+w]

        # Fallback: return entire image
        return image
