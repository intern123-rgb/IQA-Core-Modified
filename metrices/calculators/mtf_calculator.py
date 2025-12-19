"""MTF (Modulation Transfer Function) Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Union, List, Dict

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class MTFCalculator(MetricCalculator):
    """
    Calculator for MTF50 and MTF20 metrics.

    This is an eSFR-specific metric that requires slanted edge regions.
    """

    def __init__(self, **config):
        """
        Initialize MTF calculator.

        Args:
            **config: Additional configuration
        """
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.MTF50, KPIType.MTF20}

    def get_metric_type(self) -> KPIType:
        """Return primary metric type (MTF50)."""
        return KPIType.MTF50

    def get_supported_metrics(self) -> Set[KPIType]:
        """Return all supported MTF metrics."""
        return self.supported_metrics

    def get_description(self) -> str:
        """Return metric description."""
        return "Modulation Transfer Function at 50% and 20% contrast"

    def is_chart_agnostic(self) -> bool:
        """MTF is specific to eSFR charts."""
        return False

    def requires_reference_data(self) -> bool:
        """MTF does not require reference data."""
        return False

    def _extract_roi_from_patch(self, image: np.ndarray, patch: dict) -> np.ndarray:
        """
        Extract ROI image data from a patch using coordinates.

        Args:
            image: Full image array
            patch: Patch dictionary with coordinates

        Returns:
            Extracted ROI as numpy array
        """
        coords = patch['coordinates']
        x1, y1 = coords['x1'], coords['y1']
        x2, y2 = coords['x2'], coords['y2']

        # Extract ROI from image
        roi = image[y1:y2, x1:x2]
        return roi

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.MTF50,
                  **kwargs) -> Any:
        """
        Calculate MTF metric.

        Args:
            image: Input image as numpy array
            patches: List of patch dictionaries with coordinates
            mode_context: Mode context (not used for MTF)
            is_iq_analysis: If True, return full analysis data
            metric_type: Which MTF metric to calculate (MTF50 or MTF20)
            **kwargs: Additional arguments

        Returns:
            float: MTF value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported MTF metric: {metric_type}")

        try:
            # Load the image
            if image is None:
                raise ValueError(f"Failed to load image: {image}")

            if not patches or len(patches) == 0:
                raise ValueError("No patches provided for MTF calculation")

            # Process all eSFR regions (typically 5 patches)
            per_region_mtf50 = []
            per_region_mtf20 = []
            all_frequencies = None
            all_mtf_values = None
            all_esf = None
            all_lsf = None
            per_region_data = []  # Store data for each region

            for i, patch in enumerate(patches):
                try:
                    # Extract ROI from patch
                    roi_patch = self._extract_roi_from_patch(image, patch)

                    # Convert to grayscale if needed
                    if len(roi_patch.shape) == 3:
                        roi_gray = cv2.cvtColor(roi_patch, cv2.COLOR_RGB2GRAY)
                    else:
                        roi_gray = roi_patch

                    # Calculate MTF for this region
                    mtf_result = self._calculate_mtf_from_edge(roi_gray)

                    # Collect per-region MTF values
                    per_region_mtf50.append(float(mtf_result.get('mtf50', 0.0)))
                    per_region_mtf20.append(float(mtf_result.get('mtf20', 0.0)))

                    # Store complete data for each region (without ROI image for JSON serialization)
                    region_data = {
                        'region_id': i,
                        'patch_name': patch.get('name', f'Region_{i+1}'),
                        'mtf50': float(mtf_result.get('mtf50', 0.0)),
                        'mtf20': float(mtf_result.get('mtf20', 0.0)),
                        'esf': mtf_result.get('esf', []),
                        'lsf': mtf_result.get('lsf', []),
                        'frequencies': mtf_result.get('frequencies', []),
                        'mtf_values': mtf_result.get('mtf_values', [])
                    }
                    per_region_data.append(region_data)

                    # Use the first region's curve data for backward compatibility
                    if i == 0:
                        all_frequencies = mtf_result.get('frequencies', [])
                        all_mtf_values = mtf_result.get('mtf_values', [])
                        all_esf = mtf_result.get('esf', [])
                        all_lsf = mtf_result.get('lsf', [])
                        # Store first ROI for backward compatibility (will be handled by processor)
                        result_roi_image = roi_patch

                except Exception as e:
                    print(f"Warning: Failed to process region {i+1}: {e}", file=sys.stderr)
                    # Use fallback values for failed regions
                    per_region_mtf50.append(0.0)
                    per_region_mtf20.append(0.0)

            # Calculate mean values across all regions
            # Filter out 0.0 values (failed regions) unless all failed
            valid_mtf50 = [v for v in per_region_mtf50 if v > 0]
            valid_mtf20 = [v for v in per_region_mtf20 if v > 0]

            mtf50_mean = sum(valid_mtf50) / len(valid_mtf50) if valid_mtf50 else 0.0
            mtf20_mean = sum(valid_mtf20) / len(valid_mtf20) if valid_mtf20 else 0.0

            if not is_iq_analysis:
                return mtf50_mean if metric_type == KPIType.MTF50 else mtf20_mean
            else:
                # Return full results for IQ analysis with curve data
                result = {
                    'mtf50': mtf50_mean,
                    'mtf20': mtf20_mean,
                    'per_region_mtf50': per_region_mtf50,
                    'per_region_mtf20': per_region_mtf20,
                    'per_region_data': per_region_data  # Add detailed per-region data
                }

                # Add MTF curve data if available (first region for backward compatibility)
                if all_frequencies is not None and all_mtf_values is not None:
                    result['mtf_curve'] = {
                        'frequencies': all_frequencies,
                        'mtf_values': all_mtf_values
                    }

                # Add ESF and LSF data if available (first region for backward compatibility)
                if all_esf is not None and all_lsf is not None:
                     result['esf_data'] = all_esf
                     result['lsf_data'] = all_lsf

                return result

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            if is_iq_analysis:
                return {'mtf50': 0.0, 'mtf20': 0.0}
            return 0.0

    def _calculate_mtf_from_edge(self, image_roi: np.ndarray) -> Dict[str, Any]:
        """
        Calculate MTF metrics from a slanted edge ROI.

        Implements ISO 12233 / Imatest algorithm:
        1. Edge detection (centroids)
        2. Line fitting
        3. Super-sampling (ESF)
        4. Differentiation (LSF)
        5. FFT -> MTF
        """
        height, width = image_roi.shape
        data = image_roi.astype(np.float32)

        # 1. Edge Detection (Centroids)
        # Compute first derivative along X
        deriv = np.gradient(data, axis=1)

        centroids = []
        valid_rows = []

        for y in range(height):
            row_deriv = deriv[y, :]
            row_deriv_abs = np.abs(row_deriv)

            if np.sum(row_deriv_abs) == 0:
                continue

            # Center of mass
            x_indices = np.arange(width)
            centroid = np.sum(x_indices * row_deriv_abs) / np.sum(row_deriv_abs)

            centroids.append(centroid)
            valid_rows.append(y)

        centroids = np.array(centroids)
        valid_rows = np.array(valid_rows)

        if len(centroids) < 2:
            raise ValueError("Could not detect enough edge points")

        # 2. Fit Line
        # x = my + c
        poly = np.polyfit(valid_rows, centroids, 1)
        slope_inv = poly[0] # dx/dy
        intercept = poly[1]

        # 3. Super-sampling (Binning)
        oversampling = 4
        esf_bins = {} # bin_index -> list of values

        for y in range(height):
            for x in range(width):
                # Calculate distance from the fitted edge
                edge_x = slope_inv * y + intercept
                dist = (x - edge_x)

                # Bin index (4x oversampling)
                bin_idx = int(np.round(dist * oversampling))

                if bin_idx not in esf_bins:
                    esf_bins[bin_idx] = []
                esf_bins[bin_idx].append(data[y, x])

        # Compute average ESF
        sorted_indices = sorted(esf_bins.keys())
        esf_y = []

        for idx in sorted_indices:
            esf_y.append(np.mean(esf_bins[idx]))

        esf_y = np.array(esf_y)

        # 4. LSF (Line Spread Function)
        lsf = np.gradient(esf_y)

        # 5. Windowing (Hamming)
        window = np.hamming(len(lsf))
        lsf_windowed = lsf * window

        # 6. FFT
        mtf = np.abs(np.fft.fft(lsf_windowed))

        # Normalize (DC component = 1)
        if mtf[0] == 0:
            mtf[0] = 1e-9
        mtf = mtf / mtf[0]

        # Only keep the first half (positive frequencies)
        mtf = mtf[:len(mtf)//2]

        # Frequency axis
        freqs = np.fft.fftfreq(len(lsf), d=1/oversampling)
        freqs = freqs[:len(freqs)//2]

        # 7. Interpolate MTF50 and MTF20
        mtf50 = self._interpolate_mtf_val(freqs, mtf, 0.5)
        mtf20 = self._interpolate_mtf_val(freqs, mtf, 0.2)

        return {
            'mtf50': mtf50,
            'mtf20': mtf20,
            'frequencies': freqs.tolist(),
            'mtf_values': mtf.tolist(),
            'esf': esf_y.tolist(),
            'lsf': lsf.tolist()
        }

    def _interpolate_mtf_val(self, freqs, mtf, target_val):
        """Interpolate frequency where MTF equals target_val."""
        for i in range(len(mtf) - 1):
            if mtf[i] >= target_val and mtf[i+1] < target_val:
                # Linear interpolation
                slope = (mtf[i+1] - mtf[i]) / (freqs[i+1] - freqs[i])
                if slope != 0:
                    return freqs[i] + (target_val - mtf[i]) / slope
                else:
                    return freqs[i]
        return 0.0
