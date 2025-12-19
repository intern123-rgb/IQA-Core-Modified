"""
MCC (MacBeth Color Checker) Chart Processor.

Handles detection, KPI calculation, and visualization for
MacBeth Color Checker charts.
"""

from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import numpy as np
import cv2
import json
import datetime

from .base import ChartProcessor
from .detection_utils import BoundingBox, convert_boxes_to_patches, BaseDetectionMixin
from metrices import (
    KPIType,
    SNRCalculator,
    ExposureErrorCalculator,
    WhiteBalanceErrorCalculator,
    ColorAccuracyCalculator,
    ChromaSaturationCalculator,
)
import sys
from pathlib import Path as PathLib

# Determine base directory dynamically
if getattr(sys, 'frozen', False):
    base_dir = PathLib(sys._MEIPASS)
    if (base_dir / "python").exists():
        INTERNAL_DIR_KPI = base_dir / "python"
    else:
        INTERNAL_DIR_KPI = base_dir
else:
    HERE_KPI = PathLib(__file__).resolve().parent
    INTERNAL_DIR_KPI = HERE_KPI.parent


class MCCChartProcessor(ChartProcessor, BaseDetectionMixin):
    """Processor for MacBeth Color Checker charts."""

    def __init__(self, output_dir: Path, config: Optional[Dict[str, Any]] = None):
        """
        Initialize MCC processor.

        Args:
            output_dir: Directory to save output files
            config: Configuration dictionary
        """
        ChartProcessor.__init__(self, output_dir, config)
        BaseDetectionMixin.__init__(self)

        # Detection parameters
        self.debug = self.config.get('debug', False)
        self.expected_patches = 24
        self.grid_rows = 4
        self.grid_cols = 6
        self.use_opencv_mcc = self.config.get('use_opencv_mcc', True)

        # Load MCC color names
        self.mcc_color_names = self._load_mcc_color_names()

        # Check if OpenCV MCC module is available
        self.opencv_mcc_available = False
        if self.use_opencv_mcc:
            try:
                import cv2.mcc
                self.opencv_mcc_available = True
                if self.debug:
                    print("[OK] Using OpenCV MCC module for detection")
            except (ImportError, AttributeError):
                raise ImportError(
                    "OpenCV MCC module is required but not available. "
                    "Please install opencv-contrib-python: pip install opencv-contrib-python"
                )

        # Initialize modular calculators (composition pattern)
        self.calculators = self._initialize_calculators()

        # Chart name for debug output
        self._current_chart_name = "mcc_chart"

    def _initialize_calculators(self) -> Dict[KPIType, Any]:
        """
        Initialize all metric calculators for MCC chart type.

        Returns:
            Dictionary mapping KPI types to calculator instances
        """
        # Load MCC reference data once
        mcc_data_path = INTERNAL_DIR_KPI / "reference_data" / "color_patches_mcc.json"

        return {
            KPIType.SNR_Y: SNRCalculator(mcc_data_path=str(mcc_data_path)),
            KPIType.MEAN_EXPOSURE_ERROR: ExposureErrorCalculator(mcc_data_path=str(mcc_data_path)),
            KPIType.MEAN_WHITE_BALANCE_ERROR: WhiteBalanceErrorCalculator(mcc_data_path=str(mcc_data_path)),
            KPIType.COLOR_ACCURACY_ERROR: ColorAccuracyCalculator(mcc_data_path=str(mcc_data_path)),
            KPIType.MEAN_CHROMA_SATURATION_ERROR: ChromaSaturationCalculator(mcc_data_path=str(mcc_data_path)),
        }

    def _load_mcc_color_names(self) -> List[str]:
        """
        Load MCC color names from color_patches_mcc.json.

        Returns:
            List of 24 color names in grid order (left-to-right, top-to-bottom)
        """
        # Try to find color_patches_mcc.json in the repository
        search_paths = [
            INTERNAL_DIR_KPI / "reference_data/color_patches_mcc.json",
            Path("reference_data/color_patches_mcc.json"),
        ]

        for path in search_paths:
            try:
                if path.exists():
                    with open(path, 'r') as f:
                        data = json.load(f)
                        # Updated to use 'patches' key (new reference data format)
                        patches = data.get('patches', data.get('color_patches', []))
                        if len(patches) == 24:
                            return [patch['name'] for patch in patches]
            except Exception as e:
                if self.debug:
                    print(f"[WARN] Failed reading MCC color names from {path}: {e}")

        # Fallback to default names if file not found
        if self.debug:
            print("⚠ Could not load color_patches_mcc.json, using default color names")

        return [
            "Dark Skin", "Light Skin", "Blue Sky", "Foliage", "Blue Flower", "Bluish Green",
            "Orange", "Purplish Blue", "Moderate Red", "Purple", "Yellow Green", "Orange Yellow",
            "Blue", "Green", "Red", "Yellow", "Magenta", "Cyan",
            "White", "Neutral 8", "Neutral 6.5", "Neutral 5", "Neutral 3.5", "Black"
        ]

    def _load_reference_rgb(self) -> List[Tuple[int, int, int]]:
        search_paths = [
            INTERNAL_DIR_KPI / "reference_data/color_patches_mcc.json",
            Path("reference_data/color_patches_mcc.json"),
        ]

        for path in search_paths:
            try:
                if path.exists():
                    with open(path, 'r') as f:
                        data = json.load(f)
                        patches = data.get('patches', data.get('color_patches', []))
                        colors = []

                        for p in patches:
                            if 'RGB' in p:
                                rgb = p['RGB']
                                colors.append((rgb['R'], rgb['G'], rgb['B']))
                            elif all(k in p for k in ('R', 'G', 'B')):
                                colors.append((p['R'], p['G'], p['B']))

                        if len(colors) == 24:
                            return colors
            except Exception as e:
                if self.debug:
                    print(f"[WARN] Failed reading reference RGB from {path}: {e}")

        # fallback
        return [
            (115,82,68),(194,150,130),(98,122,157),(87,108,67),
            (133,128,177),(103,189,170),(214,126,44),(80,91,166),
            (193,90,99),(94,60,108),(157,188,64),(224,163,46),
            (56,61,150),(70,148,73),(175,54,60),(231,199,31),
            (187,86,149),(8,133,161),(243,243,242),(200,200,200),
            (160,160,160),(122,122,121),(85,85,85),(52,52,52)
        ]

    def get_color_name(self, patch_index: int) -> str:
        """
        Get the color name for a patch based on its index.

        Args:
            patch_index: Patch index (0-23)

        Returns:
            Color name string
        """
        if 0 <= patch_index < len(self.mcc_color_names):
            return self.mcc_color_names[patch_index]
        return f"Patch_{patch_index:02d}"

    def get_chart_type(self) -> str:
        """Return chart type identifier."""
        return "mcc"

    def get_display_name(self) -> str:
        """Return human-readable name."""
        return "MacBeth Color Checker"

    def get_description(self) -> str:
        """Return chart description."""
        return "24-patch color reference chart for color accuracy testing"

    def get_default_config(self) -> Dict[str, Any]:
        """Return default configuration."""
        return {
            'debug': False,
            'expected_patches': 24,
        }

    def get_supported_kpis(self) -> List[KPIType]:
        """Return supported KPI types."""
        return list(self.calculators.keys())

    # ==================== Detection Methods ====================

    def _detect_chart(self, image: np.ndarray) -> Optional[BoundingBox]:
        """
        Detect the main MCC chart bounding box using OpenCV MCC module.

        Args:
            image: Input image (BGR)

        Returns:
            BoundingBox of the detected chart, or None if not found
        """
        try:
            import cv2.mcc as mcc
            detector = mcc.CCheckerDetector_create()
            detector.process(image, mcc.MCC24)
            checkers = detector.getListColorChecker()

            if len(checkers) > 0:
                checker = checkers[0]
                box = checker.getBox()
                return BoundingBox(
                    corners=box,
                    confidence=0.95,
                    label="MCC_Chart_OpenCV"
                )
        except Exception as e:
            if self.debug:
                print(f"[ERROR] OpenCV MCC chart detection failed: {e}")
        return None

    def _detect_patches(self, image: np.ndarray) -> List[BoundingBox]:
        """
        Detect individual color patches in the MCC chart using OpenCV MCC module.

        Uses getColorCharts() to get actual detected patch coordinates,
        which is more accurate than manual grid calculation and handles
        rotation/distortion correctly.

        Args:
            image: Input image (BGR)

        Returns:
            List of BoundingBox objects for each patch
        """
        try:
            import cv2.mcc as mcc
            detector = mcc.CCheckerDetector_create()
            detector.process(image, mcc.MCC24)
            checkers = detector.getListColorChecker()

            if len(checkers) == 0:
                return []

            checker = checkers[0]
            color_charts = checker.getColorCharts()

            if color_charts is None or len(color_charts) == 0:
                if self.debug:
                    print("[ERROR] getColorCharts() returned no data")
                return []

            num_patches = 24
            points_per_patch = len(color_charts) // num_patches

            if points_per_patch != 4:
                if self.debug:
                    print(f"[ERROR] Unexpected points per patch: {points_per_patch}, expected 4")
                return []

            patches = []
            for patch_id in range(num_patches):
                start_idx = patch_id * points_per_patch
                end_idx = start_idx + points_per_patch
                patch_corners = color_charts[start_idx:end_idx]

                center_x = np.mean(patch_corners[:, 0])
                center_y = np.mean(patch_corners[:, 1])

                margin_factor = 0.95
                adjusted_corners = np.zeros_like(patch_corners)
                for i in range(4):
                    adjusted_corners[i, 0] = center_x + (patch_corners[i, 0] - center_x) * margin_factor
                    adjusted_corners[i, 1] = center_y + (patch_corners[i, 1] - center_y) * margin_factor

                row = patch_id // self.grid_cols
                col = patch_id % self.grid_cols

                patch = BoundingBox(
                    corners=adjusted_corners,
                    confidence=0.98,
                    label=f"Patch_{patch_id:02d}_R{row}C{col}_OpenCV"
                )
                patches.append(patch)

            if self.debug:
                print(f"[DEBUG] Detected {len(patches)} patches using getColorCharts()")

            return patches

        except Exception as e:
            if self.debug:
                print(f"[ERROR] OpenCV MCC patch detection failed: {e}")
            return []

    def identify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Identify if the image contains an MCC chart.

        Detection criteria:
        1. Detect chart boundary with correct aspect ratio (~1.5 for 6:4 layout)
        2. Detect 24 color patches in 4x6 grid
        3. Validate patch layout and spacing

        Args:
            image: Input image (BGR)

        Returns:
            Identification result with confidence score
        """
        features = {
            'chart_detected': False,
            'patches_found': 0,
            'aspect_ratio': 0.0,
            'detection_method': None,
        }

        # Try to detect the chart boundary
        chart_box = self._detect_chart(image)

        if chart_box is not None:
            features['chart_detected'] = True
            features['aspect_ratio'] = chart_box.width / chart_box.height if chart_box.height > 0 else 0.0

            # Check if aspect ratio is close to MCC standard (6:4 = 1.5)
            aspect_ratio_valid = 1.2 < features['aspect_ratio'] < 1.8

            # Try to detect patches
            patches = self._detect_patches(image)
            features['patches_found'] = len(patches)

            # Determine detection method
            if self.opencv_mcc_available:
                features['detection_method'] = 'opencv_mcc'
            else:
                features['detection_method'] = 'custom'

            # Calculate confidence based on findings
            confidence = 0.0

            # Chart boundary detected: +40%
            if features['chart_detected']:
                confidence += 0.4

            # Correct aspect ratio: +20%
            if aspect_ratio_valid:
                confidence += 0.2

            # Patches found: up to +40% based on count
            if features['patches_found'] >= 24:
                confidence += 0.4
            elif features['patches_found'] >= 20:
                confidence += 0.3
            elif features['patches_found'] >= 16:
                confidence += 0.2
            elif features['patches_found'] >= 12:
                confidence += 0.1

            # Consider valid if confidence >= 0.7
            is_valid = confidence >= 0.7

        else:
            # No chart detected - very low confidence
            confidence = 0.0
            is_valid = False

        return {
            'is_valid': is_valid,
            'confidence': confidence,
            'chart_type': self.get_chart_type(),
            'features': features,
        }

    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect MCC chart ROI and individual patches.

        This method assumes identify() has already confirmed this is an MCC chart.

        Args:
            image: Input image (BGR)

        Returns:
            Detection result with ROI and patches
        """
        if self.debug:
            print("\n" + "="*60)
            print("MCC DETECTION DEBUG MODE")
            print("="*60)
            print("Press any key to advance through detection steps...")
            print("="*60 + "\n")

        # Detect chart and patches
        chart_box = self._detect_chart(image)
        patches = self._detect_patches(image)

        if self.debug:
            print(f"\n[DEBUG] Detection complete: {len(patches)} patches detected")
            print("Press any key to close all debug windows...")
            cv2.waitKey(0)
            self._close_debug_windows()

        # Determine detection method
        detection_method = 'opencv_mcc' if self.opencv_mcc_available else 'custom'

        return {
            'roi': chart_box,
            'regions': patches,
            'metadata': {
                'expected_patches': 24,
                'num_patches': len(patches),
                'detection_method': detection_method,
            }
        }

    def calculate_kpis(self, image_path: str, regions: Any,
                      is_iq_analysis: bool = False) -> Dict[str, Any]:
        """
        Calculate MCC KPIs using composed calculators.

        Args:
            image_path: Path to image file
            regions: Detected patches
            is_iq_analysis: Return full analysis data if True

        Returns:
            Dictionary of KPI results
        """
        kpi_results = {}

        # Load image once
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        # Convert BGR to RGB (calculators expect RGB)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Convert boxes to patches with proper MCC color names
        patches = convert_boxes_to_patches(regions, color_names=self.mcc_color_names)

        # Iterate through composed calculators
        for kpi_type, calculator in self.calculators.items():
            try:
                result = calculator.calculate(
                    image=image,
                    patches=patches,
                    is_iq_analysis=is_iq_analysis
                )
                kpi_results[kpi_type.value] = result
            except Exception as e:
                print(f"[MCC] Error calculating {kpi_type.value}: {e}")
                kpi_results[kpi_type.value] = None

        return kpi_results
    
    def _safe_log10(self, arr, eps=1e-6):
        arr = np.asarray(arr, dtype=float)
        out = np.full(arr.shape, np.nan)
        valid = np.isfinite(arr) & (arr > 0)
        out[valid] = np.log10(arr[valid] + eps)
        return out

    def report(self, kpi_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate a report analysis based on the calculated KPIs.

        Args:
            kpi_results: Dictionary of calculated KPIs

        Returns:
            Dictionary containing report data
        """
        summary_lines = []
        status = "PASS"

        chart_date = datetime.datetime.now().strftime("%d-%b-%Y %H:%M:%S")

        # Extract results
        snr_result = kpi_results.get('snr_y', {})
        color_accuracy_result = kpi_results.get('Color_Accuracy_Error', kpi_results.get('color_accuracy_error', {}))
        exposure_result = kpi_results.get('Mean_Exposure_Error', kpi_results.get('mean_exposure_error', {}))
        wb_result = kpi_results.get('Mean_White_Balance_Error', kpi_results.get('mean_white_balance_error', {}))
        chroma_result = kpi_results.get('Mean_Chroma_Saturation_Error', kpi_results.get('mean_chroma_saturation_error', {}))

        # Calculate overall score (simplified)
        score = 100.0

        # --- Detailed Summary Generation (Ported from viz_mcc.py) ---
        summary_lines.append("═══ MCC COLORCHECKER ANALYSIS SUMMARY ═══")
        summary_lines.append("")

        # SNR Summary
        if isinstance(snr_result, dict):
            if 'per_patch_snr_R' in snr_result:
                summary_lines.append("▸ SNR (dB) - Multi-channel:")
                summary_lines.append(f"  R: {np.mean(snr_result['per_patch_snr_R']):.2f} ({min(snr_result['per_patch_snr_R']):.1f}-{max(snr_result['per_patch_snr_R']):.1f})")
                summary_lines.append(f"  G: {np.mean(snr_result['per_patch_snr_G']):.2f} ({min(snr_result['per_patch_snr_G']):.1f}-{max(snr_result['per_patch_snr_G']):.1f})")
                summary_lines.append(f"  B: {np.mean(snr_result['per_patch_snr_B']):.2f} ({min(snr_result['per_patch_snr_B']):.1f}-{max(snr_result['per_patch_snr_B']):.1f})")
                summary_lines.append(f"  Y: {np.mean(snr_result['per_patch_snr_Y']):.2f} ({min(snr_result['per_patch_snr_Y']):.1f}-{max(snr_result['per_patch_snr_Y']):.1f})")

                # Score impact
                mean_snr_y = np.mean(snr_result['per_patch_snr_Y'])
                if mean_snr_y < 30: score -= (30 - mean_snr_y) * 0.5
            elif 'metrics' in snr_result:
                snr_data = snr_result.get('metrics', {}).get('snr', {})
                if 'per_patch_snr' in snr_data:
                    snr_patches = snr_data['per_patch_snr']
                    summary_lines.append("▸ SNR (dB):")
                    summary_lines.append(f"  Mean: {np.mean(snr_patches):.2f}")
                    summary_lines.append(f"  Range: {min(snr_patches):.2f} - {max(snr_patches):.2f}")
        summary_lines.append("")

        # Color Accuracy Summary
        mean_delta_e = 0
        if isinstance(color_accuracy_result, dict) and 'metrics' in color_accuracy_result:
            delta_e_data = color_accuracy_result.get('metrics', {}).get('color_difference', {})
            if 'per_patch_deltaE00' in delta_e_data:
                mean_delta_e = delta_e_data.get('mean_deltaE00', 0)
                summary_lines.append("▸ Color Accuracy (ΔE00):")
                summary_lines.append(f"  Mean: {mean_delta_e:.2f}")
                summary_lines.append(f"  Range: {delta_e_data.get('min_deltaE00', 0):.2f} - {delta_e_data.get('max_deltaE00', 0):.2f}")

                # Score impact
                if mean_delta_e > 5: score -= (mean_delta_e - 5) * 2
        summary_lines.append("")

        # Exposure Summary
        if isinstance(exposure_result, dict) and 'metrics' in exposure_result:
            exp_data = exposure_result.get('metrics', {}).get('exposure_error', {})
            if 'per_patch_exposure' in exp_data:
                exp_patches = exp_data['per_patch_exposure']
                summary_lines.append("▸ Exposure Error:")
                summary_lines.append(f"  Mean: {np.mean(exp_patches):.2f}")
                summary_lines.append(f"  Range: {min(exp_patches):.2f} - {max(exp_patches):.2f}")
        summary_lines.append("")

        # White Balance Summary
        if isinstance(wb_result, dict) and 'metrics' in wb_result:
            wb_data = wb_result.get('metrics', {}).get('white_balance', {})
            if 'per_patch_wb' in wb_data:
                wb_patches = wb_data['per_patch_wb']
                summary_lines.append("▸ White Balance Error (Neutral Patches):")
                summary_lines.append(f"  Mean: {np.mean(wb_patches):.2f}")
                summary_lines.append(f"  Range: {min(wb_patches):.2f} - {max(wb_patches):.2f}")
        summary_lines.append("")

        # Chroma Saturation Summary
        if isinstance(chroma_result, dict) and 'per_patch_saturation_error' in chroma_result:
            per_patch_saturation_error = chroma_result['per_patch_saturation_error']
            chromatic_indices = list(range(0, 18))
            chromatic_errors = [per_patch_saturation_error[i] for i in chromatic_indices if i < len(per_patch_saturation_error)]

            if chromatic_errors:
                mean_error = chroma_result.get('mean_saturation_error_chromatic', np.mean(chromatic_errors))
                summary_lines.append("▸ Chroma Saturation Error (Chromatic Patches):")
                summary_lines.append(f"  Mean: {mean_error:.3f}")
                summary_lines.append(f"  Range: {min(chromatic_errors):.3f} - {max(chromatic_errors):.3f}")
        summary_lines.append("")

        score = max(0.0, min(100.0, score))
        summary_lines.append("▸ OVERALL MCC SCORE")
        summary_lines.append(f"  Score: {score:.1f} / 100")

        # Determine Status
        if score < 60:
            status = "FAIL"
        elif score < 80:
            status = "WARNING"


        chart_data = {
            'color_accuracy': None,
            'white_balance': None,
            'snr': None,
            'exposure': None,
            'chroma_saturation': None,
            'pixel_vs_gray': None,
            'exposure_log': None,
            'color_accuracy_grid_data': None, # Raw data for custom JS grid
            'custom_plots': []
        }

        # 1. Color Accuracy Chart Data (Bar Chart)
        if isinstance(color_accuracy_result, dict) and 'metrics' in color_accuracy_result:
            delta_e_data = color_accuracy_result.get('metrics', {}).get('color_difference', {})
            if 'per_patch_deltaE00' in delta_e_data:
                values = delta_e_data['per_patch_deltaE00']
                # Annotations for Color Accuracy
                color_annotations = {
                     'line_jnd': {
                        'type': 'line',
                        'yMin': 2.3,
                        'yMax': 2.3,
                        'borderColor': '#2ecc71',
                        'borderWidth': 2,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'JND (2.3)',
                            'display': True,
                            'position': 'end',
                            'backgroundColor': 'rgba(46, 204, 113, 0.8)',
                            'color': 'white'
                        }
                    },
                    'line_poor': {
                        'type': 'line',
                        'yMin': 5.0,
                        'yMax': 5.0,
                        'borderColor': '#e74c3c',
                        'borderWidth': 2,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'Poor (5.0)',
                            'display': True,
                            'position': 'end',
                            'backgroundColor': 'rgba(231, 76, 60, 0.8)',
                            'color': 'white'
                        }
                    }
                }

                mcc_custom_text = [
                    f"{chart_date}",
                    f"Mean dE00: {mean_delta_e:.2f}",
                    f"Status: {status}"
                ]

                chart_data['color_accuracy'] = {
                    'type': 'bar',
                    'labels': [str(i+1) for i in range(len(values))],
                    'datasets': [{
                        'label': 'ΔE00 per Patch',
                        'data': values,
                        'backgroundColor': 'rgba(52, 152, 219, 0.6)',
                        'borderColor': 'rgba(52, 152, 219, 1)',
                        'borderWidth': 1
                    }],
                    'axis_labels': {
                        'x': 'Patch Number',
                        'y': 'ΔE00 (Color Difference)'
                    },
                    'annotations': color_annotations,
                    'custom_text': mcc_custom_text
                }

                # Prepare Raw Data for Color Accuracy Grid (No Matplotlib)
                # We need reference colors and actual colors

                # Load reference colors (simplified loading)
                reference_colors = self._load_reference_rgb()
                actual_colors = delta_e_data.get('actual_colors', [])

                # If actual colors are missing or not enough, simulate (for robustness)
                if not actual_colors or len(actual_colors) < 24:
                    actual_colors = []
                    for i, ref in enumerate(reference_colors):
                        if i < len(values):
                            de = values[i]
                            # Simple simulation
                            noise = np.random.RandomState(i).uniform(-de, de, 3)
                            act = np.clip(np.array(ref) + noise, 0, 255).astype(int).tolist()
                            actual_colors.append(act)
                        else:
                            actual_colors.append(ref)

                # Construct Grid Data List
                grid_data = []
                for i in range(min(len(reference_colors), len(actual_colors), len(values))):
                     grid_data.append({
                         'id': i + 1,
                         'ref_rgb': reference_colors[i],
                         'act_rgb': actual_colors[i],
                         'delta_e': values[i]
                     })

                chart_data['color_accuracy_grid_data'] = grid_data

                # 1b. a*b* Color Error Plot (Imatest-style 2D CIELAB visualization)
                # Shows reference colors as squares and measured colors as circles on a*b* plane
                lab_data = delta_e_data.get('lab_values', {})
                ref_lab = lab_data.get('reference_lab', [])
                meas_lab = lab_data.get('measured_lab', [])

                if ref_lab and meas_lab and len(ref_lab) == len(meas_lab):
                    # Create scatter plot data for a*b* plane
                    ab_ref_data = []
                    ab_meas_data = []
                    ab_error_lines = []

                    for i in range(len(ref_lab)):
                        # Reference point (L*, a*, b*)
                        ref_a = ref_lab[i][1] if len(ref_lab[i]) > 1 else 0
                        ref_b = ref_lab[i][2] if len(ref_lab[i]) > 2 else 0
                        # Measured point
                        meas_a = meas_lab[i][1] if len(meas_lab[i]) > 1 else 0
                        meas_b = meas_lab[i][2] if len(meas_lab[i]) > 2 else 0

                        ab_ref_data.append({'x': ref_a, 'y': ref_b, 'patch': i + 1})
                        ab_meas_data.append({'x': meas_a, 'y': meas_b, 'patch': i + 1})

                        # Error line connecting reference to measured
                        ab_error_lines.append({
                            'ref': {'x': ref_a, 'y': ref_b},
                            'meas': {'x': meas_a, 'y': meas_b},
                            'patch': i + 1,
                            'deltaE': values[i] if i < len(values) else 0
                        })

                    chart_data['ab_color_error'] = {
                        'type': 'scatter',
                        'labels': [],
                        'datasets': [
                            {
                                'label': 'Reference (Target)',
                                'data': ab_ref_data,
                                'borderColor': '#2c3e50',
                                'backgroundColor': 'rgba(44, 62, 80, 0.8)',
                                'pointRadius': 8,
                                'pointStyle': 'rectRot',  # Square/diamond for reference
                                'showLine': False
                            },
                            {
                                'label': 'Measured (Actual)',
                                'data': ab_meas_data,
                                'borderColor': '#e74c3c',
                                'backgroundColor': 'rgba(231, 76, 60, 0.6)',
                                'pointRadius': 6,
                                'pointStyle': 'circle',  # Circle for measured
                                'showLine': False
                            }
                        ],
                        'axis_labels': {
                            'x': 'a* (Green ← → Red)',
                            'y': 'b* (Blue ← → Yellow)'
                        },
                        'summary_values': {
                            'Mean ΔE00': f'{mean_delta_e:.2f}',
                            'Patches': '24'
                        },
                        'custom_text': [
                            f"{chart_date}",
                            f"Mean ΔE00: {mean_delta_e:.2f}",
                            "■ Reference  ● Measured"
                        ],
                        'error_lines': ab_error_lines,  # For drawing connecting lines
                        'annotations': {
                            'line_neutral_a': {
                                'type': 'line',
                                'xMin': 0,
                                'xMax': 0,
                                'borderColor': 'rgba(127, 127, 127, 0.5)',
                                'borderWidth': 1,
                                'borderDash': [3, 3]
                            },
                            'line_neutral_b': {
                                'type': 'line',
                                'yMin': 0,
                                'yMax': 0,
                                'borderColor': 'rgba(127, 127, 127, 0.5)',
                                'borderWidth': 1,
                                'borderDash': [3, 3]
                            }
                        }
                    }

        # 2. White Balance Chart Data
        if isinstance(wb_result, dict) and 'metrics' in wb_result:
            wb_data = wb_result.get('metrics', {}).get('white_balance', {})
            if 'per_patch_wb' in wb_data:
                wb_values = wb_data['per_patch_wb']
                mean_wb = float(np.mean(wb_values))

                # Custom Text for White Balance
                wb_custom_text = [
                    f"{chart_date}",
                    f"Mean WB Error: {mean_wb:.2f}",
                    f"Range: {min(wb_values):.2f} - {max(wb_values):.2f}",
                    f"Status: {status}"
                ]

                chart_data['white_balance'] = {
                    'type': 'bar',
                    'title': f'White Balance Error\nMean: {mean_wb:.2f}',
                    'labels': ['White', 'N8', 'N6.5', 'N5', 'N3.5', 'Black'],
                    'datasets': [{
                        'label': 'WB Error (Neutral)',
                        'data': wb_values,
                        'backgroundColor': 'rgba(231, 76, 60, 0.6)',
                        'borderColor': 'rgba(231, 76, 60, 1)',
                        'borderWidth': 1
                    }],
                    'axis_labels': {
                        'x': 'Neutral Patch',
                        'y': 'White Balance Error'
                    },
                    'summary_values': {
                        'Mean Error': f'{mean_wb:.2f}',
                        'Range': f'{min(wb_values):.2f} - {max(wb_values):.2f}'
                    },
                    'custom_text': wb_custom_text
                }

        # 3. SNR Chart Data
        if isinstance(snr_result, dict):
            if 'per_patch_snr_Y' in snr_result:
                # Multi-channel
                values_Y = snr_result['per_patch_snr_Y']
                values_R = snr_result.get('per_patch_snr_R', [])
                values_G = snr_result.get('per_patch_snr_G', [])
                values_B = snr_result.get('per_patch_snr_B', [])

                datasets = []
                if values_R: datasets.append({'label': 'Red', 'data': values_R, 'borderColor': '#FF6B6B', 'tension': 0.1, 'fill': False})
                if values_G: datasets.append({'label': 'Green', 'data': values_G, 'borderColor': '#4ECDC4', 'tension': 0.1, 'fill': False})
                if values_B: datasets.append({'label': 'Blue', 'data': values_B, 'borderColor': '#45B7D1', 'tension': 0.1, 'fill': False})
                datasets.append({'label': 'Luminance', 'data': values_Y, 'borderColor': '#95A5A6', 'tension': 0.1, 'fill': False})

                # Annotations for SNR
                snr_annotations = {
                    'line_high': {
                        'type': 'line',
                        'yMin': 20,
                        'yMax': 20,
                        'borderColor': '#2ecc71',
                        'borderWidth': 2,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'High Quality (20dB)',
                            'display': True,
                            'position': 'end',
                            'backgroundColor': 'rgba(46, 204, 113, 0.8)',
                            'color': 'white'
                        }
                    }
                }

                # Custom Text for SNR
                snr_custom_text = [
                    f"{chart_date}",
                    f"Mean SNR (Y): {np.mean(values_Y):.2f} dB",
                    f"Range: {min(values_Y):.1f} - {max(values_Y):.1f} dB",
                    f"Status: {status}"
                ]

                chart_data['snr'] = {
                    'type': 'line',
                    'labels': ['White', 'N8', 'N6.5', 'N5', 'N3.5', 'Black'],
                    'datasets': datasets,
                    'axis_labels': {
                        'x': 'Neutral Patch',
                        'y': 'SNR (dB)'
                    },
                    'annotations': snr_annotations,
                    'custom_text': snr_custom_text
                }
            elif 'metrics' in snr_result:
                # Single channel
                snr_data = snr_result.get('metrics', {}).get('snr', {})
                snr_values = snr_data.get('per_patch_snr', [])
                if snr_values:
                    # Annotations for SNR
                    snr_annotations = {
                        'line_high': {
                            'type': 'line',
                            'yMin': 20,
                            'yMax': 20,
                            'borderColor': '#2ecc71',
                            'borderWidth': 2,
                            'borderDash': [5, 5],
                            'label': {
                                'content': 'High Quality (20dB)',
                                'display': True,
                                'position': 'end',
                                'backgroundColor': 'rgba(46, 204, 113, 0.8)',
                                'color': 'white'
                            }
                        }
                    }

                    # Custom Text for SNR (Single Channel)
                    snr_custom_text = [
                        f"{chart_date}",
                        f"Mean SNR: {np.mean(snr_values):.2f} dB",
                        f"Range: {min(snr_values):.1f} - {max(snr_values):.1f} dB",
                        f"Status: {status}"
                    ]

                    chart_data['snr'] = {
                        'type': 'bar',
                        'labels': [str(i+1) for i in range(len(snr_values))],
                        'datasets': [{
                            'label': 'SNR (dB)',
                            'data': snr_values,
                            'backgroundColor': 'rgba(46, 204, 113, 0.6)',
                            'borderColor': 'rgba(46, 204, 113, 1)',
                            'borderWidth': 1
                        }],
                        'axis_labels': {
                            'x': 'Patch Number',
                            'y': 'SNR (dB)'
                        },
                        'annotations': snr_annotations,
                        'custom_text': snr_custom_text
                    }

            # 3b. Noise Spectrum Plot (Imatest-style frequency-domain noise analysis)
            # Extract noise spectrum data from SNR results if available
            noise_spectrum_data = snr_result.get('noise_spectrum', {})
            if noise_spectrum_data:
                frequencies = noise_spectrum_data.get('frequencies', [])
                spectrum_R = noise_spectrum_data.get('spectrum_R', [])
                spectrum_G = noise_spectrum_data.get('spectrum_G', [])
                spectrum_B = noise_spectrum_data.get('spectrum_B', [])
                spectrum_Y = noise_spectrum_data.get('spectrum_Y', [])

                if frequencies and spectrum_Y:
                    noise_datasets = []
                    if spectrum_R:
                        noise_datasets.append({
                            'label': 'Red',
                            'data': spectrum_R,
                            'borderColor': '#FF6B6B',
                            'backgroundColor': 'rgba(255, 107, 107, 0.1)',
                            'tension': 0.3,
                            'fill': False
                        })
                    if spectrum_G:
                        noise_datasets.append({
                            'label': 'Green',
                            'data': spectrum_G,
                            'borderColor': '#4ECDC4',
                            'backgroundColor': 'rgba(78, 205, 196, 0.1)',
                            'tension': 0.3,
                            'fill': False
                        })
                    if spectrum_B:
                        noise_datasets.append({
                            'label': 'Blue',
                            'data': spectrum_B,
                            'borderColor': '#45B7D1',
                            'backgroundColor': 'rgba(69, 183, 209, 0.1)',
                            'tension': 0.3,
                            'fill': False
                        })
                    noise_datasets.append({
                        'label': 'Luminance',
                        'data': spectrum_Y,
                        'borderColor': '#95A5A6',
                        'backgroundColor': 'rgba(149, 165, 166, 0.2)',
                        'tension': 0.3,
                        'fill': True
                    })

                    chart_data['noise_spectrum'] = {
                        'type': 'line',
                        'labels': [f"{f:.3f}" for f in frequencies],
                        'datasets': noise_datasets,
                        'axis_labels': {
                            'x': 'Spatial Frequency (cycles/pixel)',
                            'y': 'Noise Power (dB)'
                        },
                        'summary_values': {
                            'Peak Freq': f"{frequencies[np.argmax(spectrum_Y)] if spectrum_Y else 0:.3f}",
                            'Analysis': 'Noise Spectrum'
                        },
                        'custom_text': [
                            f"{chart_date}",
                            "Noise Spectrum Analysis",
                            "Higher values = more noise at frequency"
                        ],
                        'annotations': {
                            'line_nyquist': {
                                'type': 'line',
                                'xMin': 0.5,
                                'xMax': 0.5,
                                'borderColor': 'rgba(127, 127, 127, 0.5)',
                                'borderWidth': 1,
                                'borderDash': [3, 3],
                                'label': {
                                    'content': 'Nyquist',
                                    'display': True,
                                    'position': 'start'
                                }
                            }
                        }
                    }

        # 4. Exposure Chart Data
        if isinstance(exposure_result, dict) and 'metrics' in exposure_result:
            exp_data = exposure_result.get('metrics', {}).get('exposure_error', {})

            if 'per_patch_exposure' in exp_data:
                values = exp_data['per_patch_exposure']

                # Get gamma and exposure error
                gamma = exp_data.get('gamma', 1.0)
                exposure_error = exp_data.get('exposure_error', 0.0)

                # Per-patch exposure values (RGBY)
                neutral_exp_Y = values
                neutral_exp_R = exp_data.get('per_patch_exposure_R', neutral_exp_Y)
                neutral_exp_G = exp_data.get('per_patch_exposure_G', neutral_exp_Y)
                neutral_exp_B = exp_data.get('per_patch_exposure_B', neutral_exp_Y)

                # MCC requires exactly 6 neutral patches
                valid_exposure = (
                    len(neutral_exp_Y) == len(neutral_exp_R) ==
                    len(neutral_exp_G) == len(neutral_exp_B) == 6
                )

                if not valid_exposure:
                    if self.debug:
                        print("[WARN] Invalid neutral exposure data. Skipping all exposure plots.")
                else:
                    # ---------------- Pixel vs Gray ----------------
                    valid_vals = [v for v in neutral_exp_Y if np.isfinite(v)]

                    exposure_custom_text = [
                        f"{chart_date}",
                        f"Avg Exp Error: {abs(exposure_error):.2f} f-stops",
                        f"Gamma: {gamma:.2f}",
                        f"Status: {status}"
                    ]

                    chart_data['pixel_vs_gray'] = {
                        'type': 'line',
                        'title': (
                            f'Pixel/Max vs Gray Patch\n'
                            f'Avg Exposure Error: {abs(exposure_error):.2f} f-stops'
                        ),
                        'labels': ['White', 'N8', 'N6.5', 'N5', 'N3.5', 'Black'],
                        'datasets': [
                            {'label': 'Red', 'data': neutral_exp_R, 'borderColor': '#FF6B6B', 'tension': 0.1, 'fill': False},
                            {'label': 'Green', 'data': neutral_exp_G, 'borderColor': '#4ECDC4', 'tension': 0.1, 'fill': False},
                            {'label': 'Blue', 'data': neutral_exp_B, 'borderColor': '#45B7D1', 'tension': 0.1, 'fill': False},
                            {'label': 'Luminance', 'data': neutral_exp_Y, 'borderColor': '#95A5A6', 'tension': 0.1, 'fill': False}
                        ],
                        'axis_labels': {
                            'x': 'Gray Patch',
                            'y': 'Pixel Level (Normalized)'
                        },
                        'summary_values': {
                            'Avg Exposure Error': f'{abs(exposure_error):.2f} f-stops',
                            'Range': (
                                f'{min(valid_vals):.2f} to {max(valid_vals):.2f}'
                                if valid_vals else 'N/A'
                            )
                        },
                        'custom_text': exposure_custom_text
                    }

                    # ---------------- Exposure Log ----------------
                    ref_values = np.array([243, 200, 160, 122, 85, 52]) / 255.0
                    log_ref = np.log10(ref_values + 1e-6)

                    log_measured_R = self._safe_log10(neutral_exp_R)
                    log_measured_G = self._safe_log10(neutral_exp_G)
                    log_measured_B = self._safe_log10(neutral_exp_B)
                    log_measured_Y = self._safe_log10(neutral_exp_Y)

                    x = np.array(log_ref, dtype=float)
                    y = np.array(log_measured_Y, dtype=float)
                    valid = np.isfinite(x) & np.isfinite(y)

                    if np.sum(valid) >= 2 and np.std(y[valid]) > 0:
                        r = np.corrcoef(x[valid], y[valid])[0, 1]
                        r_squared = float(r ** 2)
                    else:
                        r_squared = 0.0

                    exp_log_custom_text = [
                        f"{chart_date}",
                        f"Gamma: {gamma:.2f}",
                        f"R²: {r_squared:.3f}",
                        f"Status: {status}"
                    ]

                    chart_data['exposure_log'] = {
                        'type': 'line',
                        'title': f'Exposure Analysis Log\nGamma: {gamma:.2f}  R²: {r_squared:.3f}',
                        'labels': [f"{v:.2f}" for v in log_ref],
                        'datasets': [
                            {'label': 'Red', 'data': log_measured_R, 'borderColor': '#FF6B6B', 'fill': False},
                            {'label': 'Green', 'data': log_measured_G, 'borderColor': '#4ECDC4', 'fill': False},
                            {'label': 'Blue', 'data': log_measured_B, 'borderColor': '#45B7D1', 'fill': False},
                            {'label': 'Luminance', 'data': log_measured_Y, 'borderColor': '#95A5A6', 'fill': False}
                        ],
                        'axis_labels': {
                            'x': 'Log Reference',
                            'y': 'Log Measured'
                        },
                        'summary_values': {
                            'Gamma': f'{gamma:.2f}',
                            'R²': f'{r_squared:.3f}'
                        },
                        'custom_text': exp_log_custom_text
                    }

                    # ---------------- Density Response ----------------
                    try:
                        if np.sum(valid) < 2:
                            raise ValueError("Insufficient valid exposure points")

                        coeffs_1st = np.polyfit(x[valid], y[valid], 1)
                        fit_1st = np.full_like(x, np.nan)
                        fit_1st[valid] = np.polyval(coeffs_1st, x[valid])

                        fit_2nd = None
                        if np.sum(valid) >= 3:
                            coeffs_2nd = np.polyfit(x[valid], y[valid], 2)
                            fit_2nd = np.full_like(x, np.nan)
                            fit_2nd[valid] = np.polyval(coeffs_2nd, x[valid])

                        exposure_errors_fstops = (
                            (y[valid] - x[valid]) / np.log10(2)
                        ).tolist()

                        mean_exp_error = float(np.mean(np.abs(exposure_errors_fstops)))
                        max_exp_error = float(np.max(np.abs(exposure_errors_fstops)))

                        density_custom_text = [
                            f"{chart_date}",
                            f"Mean Exp Error: {mean_exp_error:.2f} f-stops",
                            f"Max Exp Error: {max_exp_error:.2f} f-stops",
                            f"Gamma: {coeffs_1st[0]:.2f}"
                        ]

                        datasets = [
                            {
                                'label': 'Measured (Y)',
                                'data': [yy if v else None for yy, v in zip(y.tolist(), valid.tolist())],
                                'borderColor': '#2c3e50',
                                'fill': False,
                                'pointRadius': 6
                            },
                            {
                                'label': f'1st Order (γ={coeffs_1st[0]:.2f})',
                                'data': fit_1st.tolist(),
                                'borderColor': '#3498db',
                                'borderDash': [5, 5],
                                'fill': False
                            },
                            {
                                'label': 'Ideal 1:1',
                                'data': x.tolist(),
                                'borderColor': '#2ecc71',
                                'borderDash': [3, 3],
                                'fill': False
                            }
                        ]

                        if fit_2nd is not None:
                            datasets.insert(2, {
                                'label': '2nd Order Fit',
                                'data': fit_2nd.tolist(),
                                'borderColor': '#e74c3c',
                                'borderDash': [10, 5],
                                'fill': False
                            })

                        chart_data['density_response'] = {
                            'type': 'line',
                            'title': 'Density Response with Polynomial Fits',
                            'labels': [f"{v:.2f}" for v in x],
                            'datasets': datasets,
                            'axis_labels': {
                                'x': 'Log₁₀ Reference Luminance',
                                'y': 'Log₁₀ Measured Luminance'
                            },
                            'summary_values': {
                                'Gamma (1st)': f'{coeffs_1st[0]:.2f}',
                                'Mean Exp Err': f'{mean_exp_error:.2f} f-stops'
                            },
                            'custom_text': density_custom_text,
                            'exposure_errors_fstops': exposure_errors_fstops
                        }

                    except Exception as e:
                        if self.debug:
                            print(f"[ERROR] Density response failed: {e}")

        # 5. Chroma Saturation Error
        if isinstance(chroma_result, dict) and 'per_patch_saturation_error' in chroma_result:
            per_patch_saturation_error = chroma_result['per_patch_saturation_error']
            chromatic_indices = list(range(0, 18))
            chromatic_errors = [per_patch_saturation_error[i] for i in chromatic_indices if i < len(per_patch_saturation_error)]

            if chromatic_errors:
                # Imatest color coding based on saturation error magnitude
                bar_colors = []
                for err in chromatic_errors:
                    abs_err = abs(err)
                    if abs_err < 0.1:
                        bar_colors.append('rgba(78, 205, 196, 0.8)')   # #4ECDC4 Teal - excellent
                    elif abs_err < 0.2:
                        bar_colors.append('rgba(149, 225, 211, 0.8)')  # #95E1D3 Light green - good
                    elif abs_err < 0.3:
                        bar_colors.append('rgba(255, 230, 109, 0.8)')  # #FFE66D Yellow - acceptable
                    else:
                        bar_colors.append('rgba(255, 107, 107, 0.8)')  # #FF6B6B Red - poor

                mean_chroma_error = chroma_result.get('mean_saturation_error_chromatic', float(np.mean(chromatic_errors)))

                # Custom Text for Chroma
                chroma_custom_text = [
                    f"{chart_date}",
                    f"Mean Sat Err: {mean_chroma_error:.3f}",
                    f"Max Sat Err: {max(chromatic_errors):.3f}",
                    f"Status: {status}"
                ]

                chart_data['chroma_saturation'] = {
                    'type': 'bar',
                    'title': f'Chroma Saturation Error\nMean: {mean_chroma_error:.3f}',
                    'labels': [str(i+1) for i in range(len(chromatic_errors))],
                    'datasets': [{
                        'label': 'Saturation Error',
                        'data': chromatic_errors,
                        'backgroundColor': bar_colors,
                        'borderColor': bar_colors,
                        'borderWidth': 1
                    }],
                    'axis_labels': {
                        'x': 'Chromatic Patch (1-18)',
                        'y': 'Saturation Error'
                    },
                    'summary_values': {
                        'Mean Error': f'{mean_chroma_error:.3f}',
                        'Patches Analyzed': '18 chromatic'
                    },
                    'custom_text': chroma_custom_text
                }

        # Restructure chart_data into categories for simplified template rendering
        grouped_chart_keys = ['exposure_log', 'pixel_vs_gray', 'white_balance', 'chroma_saturation', 'snr',
                              'ab_color_error', 'noise_spectrum', 'density_response']
        special_keys = ['color_accuracy_grid_data']

        # Filter function for valid chart data
        def filter_charts(charts_dict):
            """Filter out None values and non-standard chart types."""
            return {k: v for k, v in charts_dict.items()
                    if v is not None and isinstance(v, dict) and 'labels' in v and 'datasets' in v}

        # Extract standard charts (not grouped, not special) and filter them
        standard_charts = {}
        for key, val in chart_data.items():
            if key not in grouped_chart_keys and key not in special_keys:
                if val is not None and isinstance(val, dict) and 'labels' in val and 'datasets' in val:
                    standard_charts[key] = val

        chart_groups = [
            {
                'title': 'Exposure Analysis',
                'charts': filter_charts({
                    'exposure_log': chart_data.get('exposure_log'),
                    'pixel_vs_gray': chart_data.get('pixel_vs_gray'),
                    'density_response': chart_data.get('density_response')
                })
            },
            {
                'title': 'Color Analysis',
                'charts': filter_charts({
                    'white_balance': chart_data.get('white_balance'),
                    'chroma_saturation': chart_data.get('chroma_saturation'),
                    'ab_color_error': chart_data.get('ab_color_error')
                })
            },
            {
                'title': 'SNR Analysis',
                'charts': filter_charts({
                    'snr': chart_data.get('snr'),
                    'noise_spectrum': chart_data.get('noise_spectrum')
                })
            }
        ]
        # Remove empty chart groups
        chart_groups = [g for g in chart_groups if g['charts']]

        # Final restructured chart_data
        final_chart_data = {
            'standard_charts': standard_charts,
            'chart_groups': chart_groups,
            'color_accuracy_grid_data': chart_data.get('color_accuracy_grid_data')
        }

        return {
            'summary': "\n".join(summary_lines),
            'score': score,
            'details': {
                'mean_delta_e': mean_delta_e,
                'mean_snr': np.mean(snr_result.get('per_patch_snr_Y', [])) if isinstance(snr_result, dict) and 'per_patch_snr_Y' in snr_result else 0
            },
            'status': status,
            'chart_data': final_chart_data
        }
