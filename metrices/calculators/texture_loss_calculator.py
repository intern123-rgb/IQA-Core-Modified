"""Texture Loss Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class TextureLossCalculator(MetricCalculator):
    """
    Calculator for Texture Loss metrics per IEEE CPIQ 1858.

    Measures loss of fine detail due to noise reduction/sharpening
    by comparing power spectrum to ideal texture.
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.TEXTURE_LOSS}

    def get_metric_type(self) -> KPIType:
        return KPIType.TEXTURE_LOSS

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Texture Loss per IEEE CPIQ 1858"

    def is_chart_agnostic(self) -> bool:
        return False  # Needs Dead Leaves or texture pattern

    def requires_reference_data(self) -> bool:
        return False  # Uses ideal 1/f² spectrum

    def _radial_average(self, power: np.ndarray) -> np.ndarray:
        """Compute radial average of 2D power spectrum."""
        h, w = power.shape
        y, x = np.ogrid[:h, :w]
        r = np.sqrt((x - w//2)**2 + (y - h//2)**2).astype(int)

        r_max = min(h//2, w//2)
        radial_prof = np.zeros(r_max)

        for i in range(r_max):
            mask = (r == i)
            if np.sum(mask) > 0:
                radial_prof[i] = np.mean(power[mask])

        return radial_prof

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.TEXTURE_LOSS,
                  reference_texture: np.ndarray = None,
                  **kwargs) -> Any:
        """
        Calculate texture loss per IEEE CPIQ 1858.

        Args:
            image: Texture pattern image (e.g., Dead Leaves)
            reference_texture: Optional reference texture (if None, use ideal 1/f² spectrum)
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            # Convert to grayscale if needed
            if len(image.shape) == 3:
                processed_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                processed_gray = image

            # Ensure float type
            processed_gray = processed_gray.astype(float)

            # 2D FFT of processed texture
            fft_processed = np.fft.fft2(processed_gray)
            fft_processed = np.fft.fftshift(fft_processed)  # Center zero frequency
            power_processed = np.abs(fft_processed)**2

            # Get ideal or reference power spectrum
            if reference_texture is None:
                # Use ideal Dead Leaves spectrum: P(f) ∝ 1/f²
                h, w = processed_gray.shape
                fy = np.fft.fftfreq(h)[:, None]
                fx = np.fft.fftfreq(w)[None, :]

                # Shift to center
                fy = np.fft.fftshift(fy)
                fx = np.fft.fftshift(fx)

                # Radial frequency
                f_radial = np.sqrt(fx**2 + fy**2)
                f_radial[f_radial == 0] = 1e-10  # Avoid division by zero

                # Ideal Dead Leaves: P(f) ∝ 1/f²
                power_ideal = 1.0 / (f_radial**2 + 1e-10)
            else:
                # Use reference texture spectrum
                if len(reference_texture.shape) == 3:
                    ref_gray = cv2.cvtColor(reference_texture, cv2.COLOR_RGB2GRAY)
                else:
                    ref_gray = reference_texture

                ref_gray = ref_gray.astype(float)
                fft_ref = np.fft.fft2(ref_gray)
                fft_ref = np.fft.fftshift(fft_ref)
                power_ideal = np.abs(fft_ref)**2

            # Compute radial averages
            rad_processed = self._radial_average(power_processed)
            rad_ideal = self._radial_average(power_ideal)

            # Texture preservation = mean(P_processed / P_ideal)
            # Skip DC component (index 0)
            ratio = rad_processed[1:] / (rad_ideal[1:] + 1e-10)
            texture_preservation = np.mean(ratio)
            texture_preservation = np.clip(texture_preservation, 0, 1)

            # Texture loss = 1 - preservation
            texture_loss = 1.0 - texture_preservation

            if not is_iq_analysis:
                return float(texture_loss)
            else:
                # Frequency response for detailed analysis
                freqs = np.arange(len(rad_processed)) / len(rad_processed)
                loss_values = 1.0 - (rad_processed / (rad_ideal + 1e-10))
                loss_values = np.clip(loss_values, 0, 1)

                return {
                    'texture_loss': float(texture_loss),
                    'texture_preservation': float(texture_preservation),
                    'frequency_response': {
                        'frequencies': freqs[:50].tolist(),  # First 50 for readability
                        'loss_values': loss_values[:50].tolist()
                    }
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'texture_loss': 0.0}
            return 0.0
