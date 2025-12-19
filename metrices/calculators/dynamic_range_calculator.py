"""Dynamic Range Calculator - Imatest Aligned.

Implements scene-referenced SNR and quality-based dynamic range per Imatest/ISO 15739.
"""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Union, List, Dict, Set

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


# Quality thresholds in dB (per Imatest)
DR_QUALITY_THRESHOLDS = {
    'high': 20.0,       # Excellent quality - minimal visible noise
    'med_high': 12.0,   # Good quality - slight noise visible
    'medium': 6.0,      # Acceptable quality - noticeable noise
    'low': 0.0          # Minimum usable (ISO 15739 equivalent)
}


class DynamicRangeCalculator(MetricCalculator):
    """
    Calculator for DYNAMIC_RANGE metric per Imatest/ISO 15739 standards.

    Features:
    - Scene-referenced SNR calculation
    - Quality-based DR at 4 thresholds (High: 20dB, M-H: 12dB, Med: 6dB, Low: 0dB)
    - Slope-based DR limiting (prevents false DR from flare)
    - Per-channel (R, G, B, Y) analysis
    - Gamma calculation from OECF curve
    - Exposure error calculation
    """

    def __init__(self, **config):
        """
        Initialize Dynamic Range calculator.

        Args:
            **config: Additional configuration
        """
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.DYNAMIC_RANGE}

    def get_metric_type(self) -> KPIType:
        """Return DYNAMIC_RANGE metric type."""
        return KPIType.DYNAMIC_RANGE

    def get_supported_metrics(self) -> Set[KPIType]:
        """Return supported metrics."""
        return self.supported_metrics

    def get_description(self) -> str:
        """Return metric description."""
        return "Dynamic range with scene-referenced SNR per Imatest/ISO 15739"

    def is_chart_agnostic(self) -> bool:
        """Dynamic range is specific to grayscale step charts."""
        return False

    def requires_reference_data(self) -> bool:
        """Dynamic range can use optional reference data for better accuracy."""
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  **kwargs) -> Any:
        """
        Calculate DYNAMIC_RANGE metric with Imatest-aligned methodology.

        Args:
            image: Input image as numpy array
            patches: ROI patches for the image
            mode_context: Mode context with mode-specific parameters
            is_iq_analysis: If True, return full analysis data
            **kwargs: Additional arguments (reference_data)

        Returns:
            float: Dynamic range value in stops (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        try:
            # Get reference data from kwargs or mode_context
            reference_data = kwargs.get('reference_data', None)
            if reference_data is None and mode_context:
                reference_data = mode_context.get('reference_data', None)

            # If no reference data provided, create default reference
            if reference_data is None:
                num_patches = len(patches) if patches else 36
                reference_data = self._create_default_reference(num_patches)

            # Calculate dynamic range
            result = self._calculate_dynamic_range(image, patches, reference_data)

            if not is_iq_analysis:
                # Return simple scalar value for non-IQ analysis mode
                # Use low-quality DR (SNR >= 0dB) as the main metric
                return float(result.get("quality_based_dr", {}).get("low_0db", {}).get("stops", 0.0))
            else:
                return self._build_iq_analysis_result(result)

        except Exception as e:
            print(f"Error calculating dynamic range: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()

            if is_iq_analysis:
                return {
                    'total_loss': 1.0,
                    'dynamic_range': 0.0,
                    'error': str(e)
                }
            return 0.0

    def _create_default_reference(self, num_patches: int) -> Dict:
        """Create default grayscale reference data."""
        reference_data = {"color_patches": []}
        for i in range(num_patches):
            # Linear grayscale from 255 (white) to 0 (black)
            gray_value = int(255 * (1 - i / max(num_patches - 1, 1)))
            reference_data["color_patches"].append({
                "R": gray_value,
                "G": gray_value,
                "B": gray_value
            })
        return reference_data

    def _calculate_dynamic_range(self, image: np.ndarray, patches: List[Any],
                                  reference_data: Dict) -> Dict[str, Any]:
        """
        Comprehensive dynamic range calculation per Imatest methodology.

        Calculates:
        - Scene-referenced SNR per patch and channel
        - Quality-based DR at 4 thresholds
        - Slope-based DR
        - Gamma from OECF
        - Per-channel analysis
        """
        # Normalize image
        img_float = self._normalize_image(image)

        # Extract patch statistics
        patch_stats = self._extract_patch_statistics(img_float, patches)

        if not patch_stats['means_y']:
            return self._empty_result()

        # Calculate SNR in dB for all channels
        snr_db = self._calculate_snr_db(patch_stats)

        # Calculate quality-based DR for each threshold
        quality_based_dr = self._calculate_quality_based_dr(
            patch_stats['means_y'], snr_db['luminance']
        )

        # Calculate slope-based DR
        slope_based_dr = self._calculate_slope_based_dr(patch_stats['means_y'])

        # Calculate per-channel DR analysis
        channel_analysis = self._calculate_channel_analysis(patch_stats, snr_db)

        # Calculate gamma from OECF
        gamma_result = self._calculate_gamma(patch_stats['means_y'], reference_data)

        # Calculate exposure error
        exposure_error = self._calculate_exposure_error(
            patch_stats['means_y'], reference_data
        )

        # Build OECF data
        oecf_data = self._build_oecf_data(patch_stats['means_y'], reference_data)

        # Use low-quality DR as main stepwise DR (ISO 15739 equivalent)
        low_dr = quality_based_dr.get('low_0db', {'stops': 0.0, 'db': 0.0})

        return {
            "dynamic_range": {
                "stepwise_stops": low_dr['stops'],
                "stepwise_db": low_dr['db'],
                "global_db": low_dr['db'],
                "steps_used": quality_based_dr.get('steps_at_low', len(patch_stats['means_y']))
            },
            "quality_based_dr": quality_based_dr,
            "slope_based_dr": slope_based_dr,
            "gamma": gamma_result,
            "exposure_error_fstops": exposure_error,
            "oecf": oecf_data,
            "per_patch_data": self._build_per_patch_data(patch_stats, snr_db, reference_data),
            "channel_analysis": channel_analysis,
            "noise_analysis": {}
        }

    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to 0-1 float range."""
        if image.dtype == np.uint8:
            return image.astype(np.float32) / 255.0
        elif image.dtype == np.uint16:
            return image.astype(np.float32) / 65535.0
        return image.astype(np.float32)

    def _extract_patch_statistics(self, img_float: np.ndarray,
                                   patches: List[Any]) -> Dict[str, List[float]]:
        """Extract mean and std for each patch and channel."""
        stats = {
            'means_r': [], 'means_g': [], 'means_b': [], 'means_y': [],
            'stds_r': [], 'stds_g': [], 'stds_b': [], 'stds_y': [],
            'snrs_r': [], 'snrs_g': [], 'snrs_b': [], 'snrs_y': []
        }

        MIN_STD_THRESHOLD = 1e-6
        HIGH_SNR_VALUE = 10000.0  # For uniform/saturated patches

        for patch in patches:
            pixels = self._extract_patch_pixels(img_float, patch)
            if pixels is None or len(pixels) == 0:
                continue

            # Calculate per-channel statistics
            mean_r, std_r = np.mean(pixels[:, 0]), np.std(pixels[:, 0])
            mean_g, std_g = np.mean(pixels[:, 1]), np.std(pixels[:, 1])
            mean_b, std_b = np.mean(pixels[:, 2]), np.std(pixels[:, 2])

            # Calculate luminance (Rec. 709)
            lum_pixels = 0.2126 * pixels[:, 0] + 0.7152 * pixels[:, 1] + 0.0722 * pixels[:, 2]
            mean_y, std_y = np.mean(lum_pixels), np.std(lum_pixels)

            # Store means and stds
            stats['means_r'].append(mean_r)
            stats['means_g'].append(mean_g)
            stats['means_b'].append(mean_b)
            stats['means_y'].append(mean_y)
            stats['stds_r'].append(std_r)
            stats['stds_g'].append(std_g)
            stats['stds_b'].append(std_b)
            stats['stds_y'].append(std_y)

            # Calculate SNR (linear ratio)
            # For uniform patches, assign high SNR (they have effectively infinite SNR)
            def calc_snr(mean, std):
                if std > MIN_STD_THRESHOLD:
                    return mean / std
                elif mean > MIN_STD_THRESHOLD:
                    return HIGH_SNR_VALUE
                else:
                    return 0.0

            stats['snrs_r'].append(calc_snr(mean_r, std_r))
            stats['snrs_g'].append(calc_snr(mean_g, std_g))
            stats['snrs_b'].append(calc_snr(mean_b, std_b))
            stats['snrs_y'].append(calc_snr(mean_y, std_y))

        return stats

    def _calculate_snr_db(self, patch_stats: Dict) -> Dict[str, List[float]]:
        """Convert linear SNR to dB for all channels."""
        def to_db(snr_list):
            return [20 * np.log10(s) if s > 0 else -np.inf for s in snr_list]

        return {
            'red': to_db(patch_stats['snrs_r']),
            'green': to_db(patch_stats['snrs_g']),
            'blue': to_db(patch_stats['snrs_b']),
            'luminance': to_db(patch_stats['snrs_y'])
        }

    def _calculate_quality_based_dr(self, means_y: List[float],
                                     snr_db_y: List[float]) -> Dict[str, Any]:
        """
        Calculate quality-based DR at 4 Imatest thresholds.

        Returns DR where SNR >= threshold for each quality level.
        """
        quality_dr = {}
        n_patches = len(means_y)

        # Saturation level (first patch, typically brightest)
        saturation_level = means_y[0] if means_y else 1.0

        for quality_name, threshold_db in DR_QUALITY_THRESHOLDS.items():
            # Find first patch where SNR drops below threshold
            steps_at_threshold = 0
            for i, snr in enumerate(snr_db_y):
                if snr >= threshold_db:
                    steps_at_threshold = i + 1
                else:
                    break

            # Calculate DR
            dr_stops = 0.0
            dr_db = 0.0

            if steps_at_threshold > 1:
                max_val = means_y[0]
                min_val = means_y[steps_at_threshold - 1]
                if min_val > 0:
                    contrast = max_val / min_val
                    dr_stops = float(np.log2(contrast))
                    dr_db = float(20 * np.log10(contrast))

            key = f"{quality_name}_{int(threshold_db)}db"
            quality_dr[key] = {
                'stops': dr_stops,
                'db': dr_db,
                'steps': steps_at_threshold
            }

            # Store steps for low quality (used as main result)
            if quality_name == 'low':
                quality_dr['steps_at_low'] = steps_at_threshold

        return quality_dr

    def _calculate_slope_based_dr(self, means_y: List[float]) -> Dict[str, float]:
        """
        Calculate slope-based DR per Imatest methodology.

        DR ends where:
        - Highlight: Pixel level > 98% saturation
        - Shadow: Slope < 7.5% of maximum slope
        """
        if len(means_y) < 3:
            return {'stops': 0.0, 'db': 0.0, 'max_slope': 0.0}

        # Calculate log pixel levels
        epsilon = 1e-10
        log_levels = [np.log10(max(m, epsilon)) for m in means_y]

        # Calculate slopes (derivative of log pixel level)
        # Assuming uniform patch spacing in log exposure
        slopes = []
        for i in range(1, len(log_levels)):
            slope = abs(log_levels[i] - log_levels[i-1])
            slopes.append(slope)

        if not slopes:
            return {'stops': 0.0, 'db': 0.0, 'max_slope': 0.0}

        # Smooth slopes using 3-point moving average
        smoothed_slopes = []
        for i in range(len(slopes)):
            start = max(0, i - 1)
            end = min(len(slopes), i + 2)
            smoothed_slopes.append(np.mean(slopes[start:end]))

        max_slope = max(smoothed_slopes) if smoothed_slopes else 0.0
        slope_threshold = 0.075 * max_slope  # 7.5% of max slope

        # Find valid range
        # Highlight limit: first patch below 98% saturation
        highlight_idx = 0
        for i, m in enumerate(means_y):
            if m < 0.98:
                highlight_idx = i
                break

        # Shadow limit: where slope drops below threshold
        shadow_idx = len(means_y) - 1
        for i, slope in enumerate(smoothed_slopes):
            if slope < slope_threshold:
                shadow_idx = i
                break

        # Calculate DR
        dr_stops = 0.0
        dr_db = 0.0
        if shadow_idx > highlight_idx and means_y[shadow_idx] > 0:
            contrast = means_y[highlight_idx] / means_y[shadow_idx]
            dr_stops = float(np.log2(contrast))
            dr_db = float(20 * np.log10(contrast))

        return {
            'stops': dr_stops,
            'db': dr_db,
            'max_slope': float(max_slope),
            'highlight_idx': highlight_idx,
            'shadow_idx': shadow_idx
        }

    def _calculate_channel_analysis(self, patch_stats: Dict,
                                     snr_db: Dict) -> Dict[str, Dict]:
        """Calculate per-channel DR statistics."""
        channels = {
            'luminance': ('means_y', 'luminance'),
            'red': ('means_r', 'red'),
            'green': ('means_g', 'green'),
            'blue': ('means_b', 'blue')
        }

        channel_analysis = {}
        for ch_name, (means_key, snr_key) in channels.items():
            means = patch_stats[means_key]
            snr_list = snr_db[snr_key]

            # Find steps where SNR >= 0 dB
            steps = 0
            for snr in snr_list:
                if snr >= 0:
                    steps += 1
                else:
                    break

            # Calculate DR
            dr_stops = 0.0
            dr_db = 0.0
            if steps > 1 and means[steps - 1] > 0:
                contrast = means[0] / means[steps - 1]
                dr_stops = float(np.log2(contrast))
                dr_db = float(20 * np.log10(contrast))

            # Calculate mean and max SNR (filter out -inf)
            valid_snrs = [s for s in snr_list if s > -100]
            mean_snr = float(np.mean(valid_snrs)) if valid_snrs else 0.0
            max_snr = float(max(valid_snrs)) if valid_snrs else 0.0

            channel_analysis[ch_name] = {
                'dynamic_range_stops': dr_stops,
                'dynamic_range_db': dr_db,
                'steps_used': steps,
                'mean_snr': mean_snr,
                'max_snr': max_snr
            }

        return channel_analysis

    def _calculate_gamma(self, means_y: List[float],
                          reference_data: Dict) -> Dict[str, float]:
        """
        Calculate gamma from OECF curve using log-log linear fit.

        Gamma = slope of log(pixel) vs log(exposure)
        """
        if len(means_y) < 3:
            return {'value': 0.0, 'reciprocal': 0.0, 'r_squared': 0.0}

        # Get reference luminance (exposure proxy)
        ref_patches = reference_data.get("color_patches", [])
        ref_luminance = [p.get("G", 0) / 255.0 for p in ref_patches][:len(means_y)]

        if len(ref_luminance) < 3:
            ref_luminance = [1.0 - i / max(len(means_y) - 1, 1) for i in range(len(means_y))]

        # Filter out saturated and dark patches for gamma fitting
        epsilon = 1e-6
        valid_points = []
        for i, (measured, ref) in enumerate(zip(means_y, ref_luminance)):
            if 0.05 < measured < 0.95 and ref > epsilon:
                valid_points.append((ref, measured))

        if len(valid_points) < 3:
            return {'value': 0.0, 'reciprocal': 0.0, 'r_squared': 0.0}

        # Log-log linear fit: log(pixel) = gamma * log(exposure) + c
        log_exp = [np.log10(p[0]) for p in valid_points]
        log_pix = [np.log10(p[1]) for p in valid_points]

        try:
            # Linear regression
            coeffs = np.polyfit(log_exp, log_pix, 1)
            gamma = float(coeffs[0])

            # R-squared calculation
            fitted = np.polyval(coeffs, log_exp)
            ss_res = np.sum((np.array(log_pix) - fitted) ** 2)
            ss_tot = np.sum((np.array(log_pix) - np.mean(log_pix)) ** 2)
            r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

            return {
                'value': gamma,
                'reciprocal': 1.0 / gamma if gamma != 0 else 0.0,
                'r_squared': r_squared
            }
        except Exception:
            return {'value': 0.0, 'reciprocal': 0.0, 'r_squared': 0.0}

    def _calculate_exposure_error(self, means_y: List[float],
                                   reference_data: Dict) -> float:
        """
        Calculate exposure error in f-stops.

        Compares measured gray level to expected level.
        """
        if not means_y:
            return 0.0

        # Find middle gray patch (approximately 18% gray)
        # Look for patch closest to 0.18 luminance in reference
        ref_patches = reference_data.get("color_patches", [])
        ref_luminance = [p.get("G", 0) / 255.0 for p in ref_patches][:len(means_y)]

        target_gray = 0.18  # 18% gray
        closest_idx = 0
        min_diff = float('inf')

        for i, ref in enumerate(ref_luminance):
            diff = abs(ref - target_gray)
            if diff < min_diff:
                min_diff = diff
                closest_idx = i

        if closest_idx < len(means_y) and closest_idx < len(ref_luminance):
            measured = means_y[closest_idx]
            expected = ref_luminance[closest_idx]

            if measured > 0 and expected > 0:
                # Error in f-stops
                ratio = measured / expected
                error_fstops = float(np.log2(ratio))
                return error_fstops

        return 0.0

    def _build_oecf_data(self, means_y: List[float],
                          reference_data: Dict) -> Dict[str, List[float]]:
        """Build OECF (density response) data for visualization."""
        ref_patches = reference_data.get("color_patches", [])
        ref_luminance = [p.get("G", 0) / 255.0 for p in ref_patches][:len(means_y)]

        # Calculate exposure in dB (-20 * target density)
        epsilon = 1e-10
        exposure_db = []
        for ref in ref_luminance:
            if ref > epsilon:
                # Density = -log10(reflectance), Exposure dB = -20 * density
                density = -np.log10(ref)
                exp_db = -20 * density
            else:
                exp_db = -70  # Very dark
            exposure_db.append(float(exp_db))

        # Log pixel levels
        log_pixel = [float(np.log10(max(m, epsilon))) for m in means_y]

        return {
            'exposure_db': exposure_db,
            'pixel_level': [float(m) for m in means_y],
            'log_pixel_level': log_pixel
        }

    def _build_per_patch_data(self, patch_stats: Dict, snr_db: Dict,
                               reference_data: Dict) -> Dict[str, List[float]]:
        """Build per-patch data for visualization."""
        n_patches = len(patch_stats['means_y'])
        ref_patches = reference_data.get("color_patches", [])

        return {
            "measured_red": patch_stats['means_r'],
            "measured_green": patch_stats['means_g'],
            "measured_blue": patch_stats['means_b'],
            "measured_luminance": patch_stats['means_y'],
            "std_red": patch_stats['stds_r'],
            "std_green": patch_stats['stds_g'],
            "std_blue": patch_stats['stds_b'],
            "std_luminance": patch_stats['stds_y'],
            "snr_red": snr_db['red'],
            "snr_green": snr_db['green'],
            "snr_blue": snr_db['blue'],
            "snr_luminance": snr_db['luminance'],
            "reference_luminance": [p.get("G", 0)/255.0 for p in ref_patches][:n_patches],
            "reference_red": [p.get("R", 0)/255.0 for p in ref_patches][:n_patches],
            "reference_green": [p.get("G", 0)/255.0 for p in ref_patches][:n_patches],
            "reference_blue": [p.get("B", 0)/255.0 for p in ref_patches][:n_patches]
        }

    def _build_iq_analysis_result(self, result: Dict) -> Dict[str, Any]:
        """Build comprehensive IQ analysis result."""
        dr_data = result.get("dynamic_range", {})
        per_patch_data = result.get("per_patch_data", {})
        quality_dr = result.get("quality_based_dr", {})
        gamma_result = result.get("gamma", {})

        return {
            # Summary metrics
            'dynamic_range': dr_data.get('stepwise_stops', 0.0),
            'dynamic_range_db': dr_data.get('stepwise_db', 0.0),
            'global_dr_db': dr_data.get('global_db', 0.0),
            'steps_used': dr_data.get('steps_used', 0),
            'total_loss': 0.0,

            # Quality-based DR (Imatest style)
            'quality_based_dr': quality_dr,

            # Slope-based DR
            'slope_based_dr': result.get('slope_based_dr', {}),

            # Gamma from OECF
            'gamma': gamma_result.get('value', 0.0),
            'gamma_reciprocal': gamma_result.get('reciprocal', 0.0),
            'gamma_r_squared': gamma_result.get('r_squared', 0.0),

            # Exposure error
            'exposure_error_fstops': result.get('exposure_error_fstops', 0.0),

            # OECF data for visualization
            'oecf': result.get('oecf', {}),

            # Full dynamic range data
            'dynamic_range_full': dr_data,

            # Channel analysis
            'channel_analysis': result.get("channel_analysis", {}),

            # Noise analysis
            'noise_analysis': result.get("noise_analysis", {}),

            # Per-patch SNR for visualization
            'per_patch_snr': per_patch_data.get('snr_luminance', []),
            'per_patch_snr_R': per_patch_data.get('snr_red', []),
            'per_patch_snr_G': per_patch_data.get('snr_green', []),
            'per_patch_snr_B': per_patch_data.get('snr_blue', []),
            'per_patch_snr_Y': per_patch_data.get('snr_luminance', []),

            # Tonal response data for visualization
            'tonal_response': self._build_tonal_response(result),

            # Per-patch data
            'per_patch_data': per_patch_data,
        }

    def _empty_result(self) -> Dict[str, Any]:
        """Return empty result structure."""
        return {
            "dynamic_range": {"stepwise_stops": 0.0, "stepwise_db": 0.0,
                              "global_db": 0.0, "steps_used": 0},
            "quality_based_dr": {},
            "slope_based_dr": {"stops": 0.0, "db": 0.0},
            "gamma": {"value": 0.0, "reciprocal": 0.0, "r_squared": 0.0},
            "exposure_error_fstops": 0.0,
            "oecf": {},
            "per_patch_data": {},
            "channel_analysis": {},
            "noise_analysis": {}
        }

    def _extract_patch_pixels(self, image: np.ndarray, patch: Dict) -> Optional[np.ndarray]:
        """Extract pixels from a patch using either corners or coordinates."""
        if 'corners' in patch and patch['corners'] is not None:
            corners = np.array(patch['corners'], dtype=np.int32)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [corners], 255)
            pixels = image[mask == 255]
            return pixels
        elif 'coordinates' in patch:
            coords = patch['coordinates']
            x1, y1 = coords['x1'], coords['y1']
            x2, y2 = coords['x2'], coords['y2']
            roi = image[y1:y2, x1:x2]
            pixels = roi.reshape(-1, 3) if len(roi.shape) == 3 else roi.reshape(-1, 1)
            return pixels
        return None

    def _build_tonal_response(self, result: dict) -> dict:
        """Build tonal response data for visualization."""
        per_patch = result.get('per_patch_data', {})
        return {
            'ideal_luminance': per_patch.get('reference_luminance', []),
            'measured_luminance': per_patch.get('measured_luminance', []),
            'patch_indices': list(range(len(per_patch.get('measured_luminance', [])))),
            'measured_red': per_patch.get('measured_red', []),
            'measured_green': per_patch.get('measured_green', []),
            'measured_blue': per_patch.get('measured_blue', []),
            'reference_red': per_patch.get('reference_red', []),
            'reference_green': per_patch.get('reference_green', []),
            'reference_blue': per_patch.get('reference_blue', [])
        }
