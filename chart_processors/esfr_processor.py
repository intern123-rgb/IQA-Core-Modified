"""
eSFR (ISO 12233 Slanted Edge) Chart Processor.

Handles detection, KPI calculation, and visualization for
eSFR/MTF charts.
"""

from typing import Dict, List, Any, Optional
from pathlib import Path
import numpy as np
import cv2
import datetime

from .base import ChartProcessor
from .detection_utils import BoundingBox, convert_boxes_to_patches, BaseDetectionMixin, create_axis_aligned_box
from metrices import KPIType, MTFCalculator, DynamicRangeCalculator


class eSFRChartProcessor(ChartProcessor, BaseDetectionMixin):
    """Processor for eSFR/MTF charts."""

    def __init__(self, output_dir: Path, config: Optional[Dict[str, Any]] = None):
        """
        Initialize eSFR processor.

        Args:
            output_dir: Directory to save output files
            config: Configuration dictionary
        """
        ChartProcessor.__init__(self, output_dir, config)
        BaseDetectionMixin.__init__(self)

        # Detection parameters
        self.debug = self.config.get('debug', False)
        self.expected_regions = 5  # Center + 4 corners

        # Initialize modular calculators (composition pattern)
        self.calculators = self._initialize_calculators()

    def _initialize_calculators(self) -> Dict[KPIType, Any]:
        """
        Initialize all metric calculators for eSFR chart type.

        Returns:
            Dictionary mapping KPI types to calculator instances
        """
        # MTF calculator handles both MTF50 and MTF20
        mtf_calc = MTFCalculator()

        # Dynamic Range calculator for OECF patches
        dr_calc = DynamicRangeCalculator()

        return {
            KPIType.MTF50: mtf_calc,
            KPIType.MTF20: mtf_calc,
            KPIType.DYNAMIC_RANGE: dr_calc
        }

    def get_chart_type(self) -> str:
        """Return chart type identifier."""
        return "esfr"

    def get_display_name(self) -> str:
        """Return human-readable name."""
        return "eSFR ISO 12233"

    def get_description(self) -> str:
        """Return chart description."""
        return "Slanted edge chart for MTF/sharpness testing"

    def get_default_config(self) -> Dict[str, Any]:
        """Return default configuration."""
        return {
            'debug': False,
            'use_standard_positions': True,
            'expected_regions': 5,
        }

    def get_supported_kpis(self) -> List[KPIType]:
        """Return supported KPI types."""
        return list(self.calculators.keys())

    # ==================== Detection Methods ====================

    def _detect_slanted_edges(self, image: np.ndarray,
                             min_edge_length: int = 50) -> List[BoundingBox]:
        """
        Detect slanted edge regions in eSFR chart.

        Args:
            image: Input image (BGR or grayscale)
            min_edge_length: Minimum edge length to consider

        Returns:
            List of BoundingBox objects for edge regions
        """
        gray = self._preprocess_image(image)

        # Detect edges using Canny
        edges = cv2.Canny(gray, 50, 150)

        if self.debug:
            self._show_debug_image(edges, "3. Canny Edge Detection")

        # Dilate to connect nearby edges
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=2)

        if self.debug:
            self._show_debug_image(dilated, "4. Dilated Edges")

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if self.debug:
            contour_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
            self._show_debug_image(contour_img, f"5. All Contours ({len(contours)} found)")

        edge_regions = []

        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < min_edge_length * min_edge_length:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Filter by aspect ratio (edges should be elongated)
            aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0

            if aspect_ratio > 2.0:  # Elongated region
                edge_region = BoundingBox(
                    x=x, y=y, width=w, height=h,
                    confidence=0.8,
                    label=f"Edge_{i}"
                )
                edge_regions.append(edge_region)

        if self.debug:
            edge_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            for edge in edge_regions:
                cv2.rectangle(edge_img, (edge.x, edge.y), (edge.x2, edge.y2), (0, 255, 0), 2)
                cv2.putText(edge_img, edge.label, (edge.x, edge.y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            self._show_debug_image(edge_img, f"6. Detected Edge Regions ({len(edge_regions)} found)")

        return edge_regions

    def _detect_standard_positions(self, image: np.ndarray) -> List[BoundingBox]:
        """
        Detect edge regions at standard positions (center + 4 corners).

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            List of 5 BoundingBox objects for standard positions
        """
        h, w = image.shape[:2]

        if self.debug:
            print(f"[DEBUG] Image size: {w}x{h}")

        # Define standard ROI positions
        roi_size_w = w // 5
        roi_size_h = h // 5

        if self.debug:
            print(f"[DEBUG] ROI size: {roi_size_w}x{roi_size_h}")

        positions = [
            ("Center", w // 2 - roi_size_w // 2, h // 2 - roi_size_h // 2),
            ("TopLeft", w // 10, h // 10),
            ("TopRight", w - w // 10 - roi_size_w, h // 10),
            ("BottomLeft", w // 10, h - h // 10 - roi_size_h),
            ("BottomRight", w - w // 10 - roi_size_w, h - h // 10 - roi_size_h),
        ]

        regions = []
        for label, x, y in positions:
            region = create_axis_aligned_box(
                x, y, x + roi_size_w, y + roi_size_h,
                confidence=1.0,
                label=f"SFR_{label}"
            )
            regions.append(region)

        if self.debug:
            # Show standard positions
            pos_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

            for i, region in enumerate(regions):
                color = colors[i % len(colors)]
                cv2.rectangle(pos_img, (region.x, region.y), (region.x2, region.y2), color, 3)

                # Add label
                label_text = region.label.replace("SFR_", "")
                cv2.putText(pos_img, label_text, (region.x + 10, region.y + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            self._show_debug_image(pos_img, f"3. Standard eSFR Positions ({len(regions)} regions)")

        return regions

    def identify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Identify if the image contains an eSFR chart using DINOv3.

        Args:
            image: Input image (BGR)

        Returns:
            Identification result with confidence score
        """
        from .identification_utils import identify_chart_with_reference

        # Construct full path to reference chart
        project_root = Path(__file__).resolve().parents[1]
        ref_path = project_root / "reference_data" / "esfr_chart.png"

        # Use DINOv3 identification
        result = identify_chart_with_reference(
            query_image=image,
            reference_image_path=str(ref_path),
            threshold=0.6
        )

        result['chart_type'] = self.get_chart_type()

        # Add features dict if not present (for compatibility)
        if 'features' not in result:
            result['features'] = {
                'similarity': result.get('similarity', 0.0),
                'method': 'dinov2'
            }

        return result


    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect eSFR regions using SIFT-RANSAC homography-based detection.

        This method assumes identify() has already confirmed this is an eSFR chart.

        Args:
            image: Input image (BGR)

        Returns:
            Detection result with regions
        """
        if self.debug:
            print("\\n" + "="*60)
            print("eSFR DETECTION DEBUG MODE")
            print("="*60)
            print("Press any key to advance through detection steps...")
            print("="*60 + "\\n")

        # Use SIFT-RANSAC homography-based detection
        from .sift_detection_utils import warp_patches_with_sift_ransac

        project_root = Path(__file__).resolve().parents[1]
        ref_path = str(project_root /"reference_data" / "esfr_chart.png")
        patches_json_path = str(project_root / "reference_data" / "chart_patches_esfr.json")

        regions = warp_patches_with_sift_ransac(
            target_image=image,
            ref_image_path=ref_path,
            patches_json_path=patches_json_path,
            debug=True  # Always enable debug for now
        )

        detection_method = "sift_ransac"
        if len(regions) == 0:
            print("[WARNING] SIFT-RANSAC detection failed, falling back to standard positions")
            detection_method = "fallback_standard"
            use_standard = self.config.get('use_standard_positions', True)
            if use_standard:
                regions = self._detect_standard_positions(image)
            else:
                regions = self._detect_slanted_edges(image)

        # Count by type
        edge_count = sum(1 for r in regions if r.label.startswith('SFR_'))
        oecf_count = sum(1 for r in regions if r.label.startswith('OECF_'))

        print(f"[eSFR] Detection complete: {len(regions)} total regions")
        print(f"[eSFR] Edge regions: {edge_count}, OECF patches: {oecf_count}")

        if self.debug:
            print(f"\\n[DEBUG] Detection complete: {len(regions)} regions detected")
            print("Press any key to close all debug windows...")
            cv2.waitKey(0)
            self._close_debug_windows()

        return {
            'roi': None,  # eSFR doesn't have a single ROI boundary
            'regions': regions,
            'metadata': {
                'num_regions': len(regions),
                'detection_method': detection_method,
                'edge_regions': edge_count,
                'oecf_patches': oecf_count
            }
        }

    def calculate_kpis(self, image_path: str, regions: Any,
                      is_iq_analysis: bool = False) -> Dict[str, Any]:
        """
        Calculate eSFR KPIs (MTF50, MTF20) using composed calculators.

        Args:
            image_path: Path to image file
            regions: Detected regions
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

        patches = convert_boxes_to_patches(regions)

        # Store image and patches for ROI extraction in report method
        self._current_image = image
        self._current_patches = patches

        # Iterate through composed calculators
        for kpi_type, calculator in self.calculators.items():
            try:
                # Special handling for Dynamic Range calculator
                if kpi_type == KPIType.DYNAMIC_RANGE:
                    # Filter for OECF patches only
                    oecf_patches = [p for p in patches if p.get('name', '').startswith('OECF_Patch')]
                    if not oecf_patches:
                        continue

                    result = calculator.calculate(
                        image=image,
                        patches=oecf_patches,
                        is_iq_analysis=is_iq_analysis
                    )
                else:
                    # Filter for SFR patches only for MTF/LCA
                    sfr_patches = [p for p in patches if p.get('name', '').startswith('SFR_')]
                    if not sfr_patches:
                        continue

                    # Standard calculation for other metrics
                    result = calculator.calculate(
                        image=image,
                        patches=sfr_patches,
                        metric_type=kpi_type,
                        is_iq_analysis=is_iq_analysis
                    )
                kpi_results[kpi_type.value] = result
            except Exception as e:
                print(f"[eSFR] Error calculating {kpi_type.value}: {e}")
                kpi_results[kpi_type.value] = None

        return kpi_results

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

        # Extract results
        mtf50_result = kpi_results.get('mtf50', {})
        mtf20_result = kpi_results.get('mtf20', {})

        # Calculate overall score (simplified)
        score = 100.0

        # --- Detailed Summary Generation (Ported from viz_esfr.py) ---
        summary_lines.append("═══ eSFR MTF ANALYSIS SUMMARY ═══")
        summary_lines.append("")

        # Extract per-region values
        per_region_mtf50 = mtf50_result.get('per_region_mtf50', []) if isinstance(mtf50_result, dict) else []
        per_region_mtf20 = mtf20_result.get('per_region_mtf20', []) if isinstance(mtf20_result, dict) else []

        mtf50_value = np.mean(per_region_mtf50) if len(per_region_mtf50) > 0 else 0
        mtf20_value = np.mean(per_region_mtf20) if len(per_region_mtf20) > 0 else 0

        mtf50_min = np.min(per_region_mtf50) if len(per_region_mtf50) > 0 else 0
        mtf50_max = np.max(per_region_mtf50) if len(per_region_mtf50) > 0 else 0
        mtf20_min = np.min(per_region_mtf20) if len(per_region_mtf20) > 0 else 0
        mtf20_max = np.max(per_region_mtf20) if len(per_region_mtf20) > 0 else 0

        summary_lines.append("▸ MTF50 (cycles/pixel):")
        summary_lines.append(f"  Mean:  {mtf50_value:.4f}")
        summary_lines.append(f"  Range: {mtf50_min:.4f} - {mtf50_max:.4f}")
        summary_lines.append("")

        summary_lines.append("▸ MTF20 (cycles/pixel):")
        summary_lines.append(f"  Mean:  {mtf20_value:.4f}")
        summary_lines.append(f"  Range: {mtf20_min:.4f} - {mtf20_max:.4f}")
        summary_lines.append("")

        summary_lines.append(f"Regions analyzed: {len(per_region_mtf50)}")
        summary_lines.append("")

        # Score calculation
        if mtf50_value < 0.2:
            score -= (0.2 - mtf50_value) * 200

        score = max(0.0, min(100.0, score))
        summary_lines.append("▸ OVERALL SHARPNESS SCORE")
        summary_lines.append(f"  Score: {score:.1f} / 100")

        # Determine Status
        if mtf50_value < 0.1:
            status = "FAIL"
        elif mtf50_value < 0.2:
            status = "WARNING"

        # Prepare Chart Data
        chart_data = {
            'mtf_curve': None,
            'mtf50_per_region': None
        }

        # 1. MTF Curve
        if isinstance(mtf50_result, dict) and 'mtf_curve' in mtf50_result:
            mtf_curve = mtf50_result['mtf_curve']
            if 'frequencies' in mtf_curve and 'mtf_values' in mtf_curve:
                # Convert MTF values to percentage for display
                mtf_values_pct = [v * 100 for v in mtf_curve['mtf_values']]
                # 1.1 Annotations for MTF Curve
                mtf_curve_annotations = {
                    'line_nyquist': {
                        'type': 'line',
                        'yMin': 0.5,
                        'yMax': 0.5,
                        'borderColor': '#95a5a6',
                        'borderWidth': 1,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'Nyquist (0.5)',
                            'display': True,
                            'position': 'end',
                            'backgroundColor': 'rgba(149, 165, 166, 0.8)',
                            'color': 'white'
                        }
                    },
                    'line_excellent': {
                        'type': 'line',
                        'yMin': 0.4,
                        'yMax': 0.4,
                        'borderColor': '#2ecc71',
                        'borderWidth': 2,
                        'borderDash': [6, 6],
                        'label': {
                            'content': 'Excellent (0.4)',
                            'display': True,
                            'position': 'end',
                             'backgroundColor': 'rgba(46, 204, 113, 0.8)',
                             'color': 'white'
                        }
                    },
                    'line_poor': {
                        'type': 'line',
                        'yMin': 0.2,
                        'yMax': 0.2,
                        'borderColor': '#e74c3c',
                        'borderWidth': 2,
                        'borderDash': [6, 6],
                        'label': {
                            'content': 'Poor (0.2)',
                            'display': True,
                            'position': 'end',
                            'backgroundColor': 'rgba(231, 76, 60, 0.8)',
                            'color': 'white'
                        }
                    }
                }

                # 1.2 Custom Text Overlay
                chart_date = datetime.datetime.now().strftime("%d-%b-%Y %H:%M:%S")
                esfr_custom_text = [
                    f"{chart_date}",
                    f"Mean MTF50: {mtf50_value:.4f} cy/px",
                    f"Mean MTF20: {mtf20_value:.4f} cy/px",
                    f"Status: {status}"
                ]

                chart_data['mtf_curve'] = {
                    'type': 'line',
                    'labels': [f"{f:.2f}" for f in mtf_curve['frequencies']],
                    'datasets': [{
                        'label': 'MTF Response (%)',
                        'data': mtf_values_pct,
                        'borderColor': '#3498db',
                        'backgroundColor': 'rgba(52, 152, 219, 0.2)',
                        'tension': 0.1,
                        'fill': True
                    }],
                    'axis_labels': {
                        'x': 'Frequency (cycles/pixel)',
                        'y': 'MTF (%)'
                    },
                    'summary_values': {
                        'MTF50': f'{mtf50_value:.4f}',
                        'MTF20': f'{mtf20_value:.4f}'
                    },
                    'annotations': mtf_curve_annotations,
                    'custom_text': esfr_custom_text
                }

        # 1.1 ESF and LSF Plots - Multi-Region with Tabs
        if isinstance(mtf50_result, dict) and 'per_region_data' in mtf50_result:
            per_region_data = mtf50_result['per_region_data']

            # Save ROI images and prepare tabbed data
            edge_tabs_data = []
            for region_data in per_region_data:
                region_id = region_data['region_id']
                patch_name = region_data['patch_name']

                # Extract and encode ROI image as base64
                roi_image_data_uri = None
                if hasattr(self, '_current_image') and hasattr(self, '_current_patches'):
                    import os
                    import base64
                    try:
                        # Get SFR patches
                        sfr_patches = [p for p in self._current_patches if p.get('name', '').startswith('SFR_')]
                        if region_id < len(sfr_patches):
                            # Get the patch for this region
                            patch = sfr_patches[region_id]
                            coords = patch['coordinates']
                            x1, y1 = coords['x1'], coords['y1']
                            x2, y2 = coords['x2'], coords['y2']

                            # Extract ROI from image
                            roi = self._current_image[y1:y2, x1:x2]

                            # Convert RGB to BGR for encoding
                            roi_bgr = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR) if len(roi.shape) == 3 else roi

                            # Encode as PNG in memory
                            success, buffer = cv2.imencode('.png', roi_bgr)
                            if success:
                                # Convert to base64 data URI
                                img_base64 = base64.b64encode(buffer).decode('utf-8')
                                roi_image_data_uri = f"data:image/png;base64,{img_base64}"
                                print(f"[DEBUG] Encoded ROI for region {region_id} as base64 ({len(img_base64)} bytes)")
                    except Exception as e:
                        print(f"[DEBUG] Failed to encode ROI for region {region_id}: {e}")
                        roi_image_data_uri = None

                # Prepare tab data
                tab_data = {
                    'region_id': region_id,
                    'patch_name': patch_name,
                    'mtf50': region_data['mtf50'],
                    'mtf20': region_data['mtf20'],
                    'roi_image_data_uri': roi_image_data_uri,
                    'esf_chart': {
                        'type': 'line',
                        'labels': [str(i) for i in range(len(region_data['esf']))],
                        'datasets': [{
                            'label': f'ESF - {patch_name}',
                            'data': region_data['esf'],
                            'borderColor': '#e74c3c',
                            'backgroundColor': 'rgba(231, 76, 60, 0.2)',
                            'tension': 0.1,
                            'fill': True
                        }],
                        'axis_labels': {
                            'x': 'Pixel Position',
                            'y': 'Pixel Value'
                        }
                    },
                    'lsf_chart': {
                        'type': 'line',
                        'labels': [str(i) for i in range(len(region_data['lsf']))],
                        'datasets': [{
                            'label': f'LSF - {patch_name}',
                            'data': region_data['lsf'],
                            'borderColor': '#2ecc71',
                            'backgroundColor': 'rgba(46, 204, 113, 0.2)',
                            'tension': 0.1,
                            'fill': True
                        }],
                        'axis_labels': {
                            'x': 'Pixel Position',
                            'y': 'Derivative (LSF)'
                        }
                    }
                }
                edge_tabs_data.append(tab_data)

            # Debug: Check data structure
            print(f"[DEBUG] Created {len(edge_tabs_data)} edge tabs")
            for i, tab in enumerate(edge_tabs_data):
                print(f"[DEBUG] Tab {i}: region_id={tab.get('region_id')}, patch_name={tab.get('patch_name')}")
                print(f"[DEBUG]   ESF data points: {len(tab.get('esf_chart', {}).get('datasets', [{}])[0].get('data', []))}")
                print(f"[DEBUG]   LSF data points: {len(tab.get('lsf_chart', {}).get('datasets', [{}])[0].get('data', []))}")

            # Add tabbed data to chart_data
            chart_data['edge_analysis_tabs'] = edge_tabs_data
        else:
            # Fallback to single ESF/LSF for backward compatibility
            if isinstance(mtf50_result, dict):
                # ESF Plot
                if 'esf_data' in mtf50_result:
                    esf_data = mtf50_result['esf_data']
                    chart_data['edge_spread_function'] = {
                        'type': 'line',
                        'labels': [str(i) for i in range(len(esf_data))],
                        'datasets': [{
                            'label': 'Edge Spread Function (ESF)',
                            'data': esf_data,
                            'borderColor': '#e74c3c',
                            'backgroundColor': 'rgba(231, 76, 60, 0.2)',
                            'tension': 0.1,
                            'fill': True
                        }]
                    }

                # LSF Plot
                if 'lsf_data' in mtf50_result:
                    lsf_data = mtf50_result['lsf_data']
                    chart_data['line_spread_function'] = {
                        'type': 'line',
                        'labels': [str(i) for i in range(len(lsf_data))],
                        'datasets': [{
                            'label': 'Line Spread Function (LSF)',
                            'data': lsf_data,
                            'borderColor': '#2ecc71',
                            'backgroundColor': 'rgba(46, 204, 113, 0.2)',
                            'tension': 0.1,
                            'fill': True
                        }]
                    }

        # 2. MTF50 & MTF20 Per Region (Grouped Bar Chart)
        if per_region_mtf50 and per_region_mtf20:

            # Custom text for per-region chart
            region_custom_text = [
                f"{chart_date}",
                f"Mean MTF50: {mtf50_value:.4f}",
                f"Mean MTF20: {mtf20_value:.4f}",
                f"Regions: {len(per_region_mtf50)}"
            ]

            chart_data['mtf_per_region'] = {
                'type': 'bar',
                'labels': [str(i+1) for i in range(len(per_region_mtf50))],
                'datasets': [
                    {
                        'label': 'MTF50',
                        'data': per_region_mtf50,
                        'backgroundColor': 'rgba(84, 153, 199, 0.6)',
                        'borderColor': 'rgba(84, 153, 199, 1)',
                        'borderWidth': 1
                    },
                    {
                        'label': 'MTF20',
                        'data': per_region_mtf20,
                        'backgroundColor': 'rgba(241, 148, 138, 0.6)',
                        'borderColor': 'rgba(241, 148, 138, 1)',
                        'borderWidth': 1
                    }
                ],
                'axis_labels': {
                    'x': 'Region Number',
                    'y': 'MTF Value (cycles/pixel)'
                },
                'summary_values': {
                    'Mean MTF50': f'{mtf50_value:.4f}',
                    'Mean MTF20': f'{mtf20_value:.4f}'
                },
                'custom_text': region_custom_text
            }

        # 2b. Edge Roughness Analysis (Imatest-style periodic vs aperiodic noise)
        # Extract edge roughness data if available from MTF results
        if isinstance(mtf50_result, dict) and 'edge_roughness' in mtf50_result:
            roughness_data = mtf50_result['edge_roughness']
            roughness_spectrum = roughness_data.get('spectrum', [])
            roughness_freq = roughness_data.get('frequencies', [])
            periodic_component = roughness_data.get('periodic', [])
            aperiodic_component = roughness_data.get('aperiodic', [])
            total_roughness = roughness_data.get('total_roughness', 0)
            periodic_roughness = roughness_data.get('periodic_roughness', 0)
            aperiodic_roughness = roughness_data.get('aperiodic_roughness', 0)

            if roughness_spectrum and roughness_freq:
                roughness_datasets = [
                    {
                        'label': 'Total Roughness',
                        'data': roughness_spectrum,
                        'borderColor': '#2c3e50',
                        'backgroundColor': 'rgba(44, 62, 80, 0.2)',
                        'tension': 0.3,
                        'fill': True
                    }
                ]

                if periodic_component:
                    roughness_datasets.append({
                        'label': 'Periodic (structured)',
                        'data': periodic_component,
                        'borderColor': '#e74c3c',
                        'borderDash': [5, 5],
                        'tension': 0.3,
                        'fill': False
                    })

                if aperiodic_component:
                    roughness_datasets.append({
                        'label': 'Aperiodic (random)',
                        'data': aperiodic_component,
                        'borderColor': '#3498db',
                        'borderDash': [3, 3],
                        'tension': 0.3,
                        'fill': False
                    })

                chart_data['edge_roughness'] = {
                    'type': 'line',
                    'labels': [f"{f:.3f}" for f in roughness_freq],
                    'datasets': roughness_datasets,
                    'axis_labels': {
                        'x': 'Frequency (cycles/pixel)',
                        'y': 'Roughness Amplitude'
                    },
                    'summary_values': {
                        'Total': f'{total_roughness:.4f}',
                        'Periodic': f'{periodic_roughness:.4f}',
                        'Aperiodic': f'{aperiodic_roughness:.4f}'
                    },
                    'custom_text': [
                        f"{chart_date}",
                        f"Total Roughness: {total_roughness:.4f}",
                        f"Periodic: {periodic_roughness:.4f} | Aperiodic: {aperiodic_roughness:.4f}"
                    ],
                    'annotations': {
                        'line_nyquist': {
                            'type': 'line',
                            'xMin': 0.5,
                            'xMax': 0.5,
                            'borderColor': 'rgba(127, 127, 127, 0.5)',
                            'borderWidth': 1,
                            'borderDash': [3, 3]
                        }
                    }
                }

        # 2c. Lens-Style MTF Plot (Canon/Nikon/Zeiss format with radial/tangential curves)
        # Extract radial/tangential MTF data if available
        if isinstance(mtf50_result, dict):
            radial_mtf = mtf50_result.get('radial_mtf', {})
            tangential_mtf = mtf50_result.get('tangential_mtf', {})

            # If we have per-region data, we can compute radial/tangential approximation
            if per_region_mtf50 and len(per_region_mtf50) >= 5:
                # Approximate radial/tangential from region data
                # Typically: center region is index 0, corners are last indices
                num_regions = len(per_region_mtf50)

                # Create image height positions (0 = center, 1 = corner)
                # Assuming regions are arranged from center outward
                image_heights = np.linspace(0, 1, num_regions).tolist()

                # For lens-style plots, we show MTF at specific frequencies (10, 20, 30, 40 lp/mm equivalent)
                # Using MTF50 and MTF20 as proxies for different frequency responses
                lens_datasets = [
                    {
                        'label': 'MTF50 (Sagittal)',
                        'data': per_region_mtf50,
                        'borderColor': '#2c3e50',
                        'tension': 0.3,
                        'fill': False,
                        'pointRadius': 4
                    },
                    {
                        'label': 'MTF20 (Sagittal)',
                        'data': per_region_mtf20,
                        'borderColor': '#2c3e50',
                        'borderDash': [5, 5],
                        'tension': 0.3,
                        'fill': False,
                        'pointRadius': 4
                    }
                ]

                # Add radial/tangential if available
                if radial_mtf.get('mtf50'):
                    lens_datasets.append({
                        'label': 'MTF50 (Radial)',
                        'data': radial_mtf['mtf50'],
                        'borderColor': '#e74c3c',
                        'tension': 0.3,
                        'fill': False,
                        'pointRadius': 4
                    })
                if tangential_mtf.get('mtf50'):
                    lens_datasets.append({
                        'label': 'MTF50 (Tangential)',
                        'data': tangential_mtf['mtf50'],
                        'borderColor': '#3498db',
                        'tension': 0.3,
                        'fill': False,
                        'pointRadius': 4
                    })

                chart_data['lens_style_mtf'] = {
                    'type': 'line',
                    'title': 'Lens-Style MTF (Center to Corner)',
                    'labels': [f"{h:.1%}" for h in image_heights],
                    'datasets': lens_datasets,
                    'axis_labels': {
                        'x': 'Image Height (0% = Center, 100% = Corner)',
                        'y': 'MTF (cycles/pixel)'
                    },
                    'summary_values': {
                        'Center MTF50': f'{per_region_mtf50[0]:.4f}' if per_region_mtf50 else 'N/A',
                        'Corner MTF50': f'{per_region_mtf50[-1]:.4f}' if per_region_mtf50 else 'N/A'
                    },
                    'custom_text': [
                        f"{chart_date}",
                        f"Center MTF50: {per_region_mtf50[0]:.4f}" if per_region_mtf50 else "",
                        f"Corner MTF50: {per_region_mtf50[-1]:.4f}" if per_region_mtf50 else "",
                        "Solid = Sagittal | Dashed = Meridional"
                    ],
                    'annotations': {
                        'line_excellent': {
                            'type': 'line',
                            'yMin': 0.3,
                            'yMax': 0.3,
                            'borderColor': 'rgba(46, 204, 113, 0.5)',
                            'borderWidth': 1,
                            'borderDash': [3, 3],
                            'label': {
                                'content': 'Excellent',
                                'display': True,
                                'position': 'end'
                            }
                        }
                    }
                }

        # 2d. 3D MTF Plot (Pseudocolor surface visualization)
        # Create data structure for 3D surface plot showing spatial MTF variation
        if isinstance(mtf50_result, dict):
            mtf_map = mtf50_result.get('mtf_spatial_map', {})
            region_positions = mtf50_result.get('region_positions', [])

            # If we have per-region data with positions, create a 2D map
            if per_region_mtf50 and region_positions:
                # Create grid data for surface plot
                x_positions = [pos.get('x', i) for i, pos in enumerate(region_positions)]
                y_positions = [pos.get('y', 0) for pos in region_positions]

                chart_data['mtf_3d_surface'] = {
                    'type': 'surface_3d',
                    'title': 'MTF50 Spatial Distribution',
                    'data': {
                        'x': x_positions,
                        'y': y_positions,
                        'z': per_region_mtf50,
                        'colorscale': 'viridis'  # Pseudocolor scale
                    },
                    'axis_labels': {
                        'x': 'X Position (pixels)',
                        'y': 'Y Position (pixels)',
                        'z': 'MTF50 (cycles/pixel)'
                    },
                    'summary_values': {
                        'Max MTF50': f'{max(per_region_mtf50):.4f}',
                        'Min MTF50': f'{min(per_region_mtf50):.4f}',
                        'Uniformity': f'{(min(per_region_mtf50)/max(per_region_mtf50)*100):.1f}%' if max(per_region_mtf50) > 0 else 'N/A'
                    },
                    'custom_text': [
                        f"{chart_date}",
                        f"Max MTF50: {max(per_region_mtf50):.4f}",
                        f"Min MTF50: {min(per_region_mtf50):.4f}",
                        "Pseudocolor: Blue=Low, Yellow=High"
                    ]
                }
            elif per_region_mtf50:
                # Create a heatmap-style 2D representation if no positions available
                # Arrange regions in a grid pattern
                num_regions = len(per_region_mtf50)
                grid_size = int(np.ceil(np.sqrt(num_regions)))

                # Pad data to fill grid
                padded_data = per_region_mtf50 + [0] * (grid_size * grid_size - num_regions)
                grid_data = [padded_data[i*grid_size:(i+1)*grid_size] for i in range(grid_size)]

                chart_data['mtf_heatmap'] = {
                    'type': 'heatmap',
                    'title': 'MTF50 Spatial Heatmap',
                    'data': grid_data,
                    'colorscale': {
                        'min': min(per_region_mtf50),
                        'max': max(per_region_mtf50),
                        'colors': ['#3498db', '#2ecc71', '#f1c40f', '#e74c3c']  # Blue to Red
                    },
                    'axis_labels': {
                        'x': 'Column',
                        'y': 'Row'
                    },
                    'summary_values': {
                        'Max MTF50': f'{max(per_region_mtf50):.4f}',
                        'Min MTF50': f'{min(per_region_mtf50):.4f}'
                    },
                    'custom_text': [
                        f"{chart_date}",
                        f"Regions: {num_regions}",
                        f"Grid: {grid_size}×{grid_size}"
                    ]
                }

        # 2e. Wedge Analysis Integration (Aliasing onset and frequency response)
        # Extract wedge pattern analysis data if available
        if isinstance(mtf50_result, dict):
            wedge_data = mtf50_result.get('wedge_analysis', {})
            if wedge_data:
                wedge_frequencies = wedge_data.get('frequencies', [])
                wedge_response = wedge_data.get('response', [])
                aliasing_onset = wedge_data.get('aliasing_onset_freq', 0)
                nyquist_freq = wedge_data.get('nyquist_frequency', 0.5)
                aliasing_level = wedge_data.get('aliasing_level', 0)

                if wedge_frequencies and wedge_response:
                    wedge_datasets = [
                        {
                            'label': 'Wedge Response',
                            'data': wedge_response,
                            'borderColor': '#2c3e50',
                            'backgroundColor': 'rgba(44, 62, 80, 0.2)',
                            'tension': 0.3,
                            'fill': True
                        }
                    ]

                    # Add aliasing component if available
                    aliasing_response = wedge_data.get('aliasing_response', [])
                    if aliasing_response:
                        wedge_datasets.append({
                            'label': 'Aliasing Component',
                            'data': aliasing_response,
                            'borderColor': '#e74c3c',
                            'borderDash': [5, 5],
                            'tension': 0.3,
                            'fill': False
                        })

                    chart_data['wedge_analysis'] = {
                        'type': 'line',
                        'title': 'Wedge Pattern Analysis (Aliasing Onset)',
                        'labels': [f"{f:.3f}" for f in wedge_frequencies],
                        'datasets': wedge_datasets,
                        'axis_labels': {
                            'x': 'Spatial Frequency (cycles/pixel)',
                            'y': 'Response Level'
                        },
                        'summary_values': {
                            'Aliasing Onset': f'{aliasing_onset:.3f} cy/px',
                            'Nyquist': f'{nyquist_freq:.3f} cy/px',
                            'Aliasing Level': f'{aliasing_level:.1%}'
                        },
                        'custom_text': [
                            f"{chart_date}",
                            f"Aliasing Onset: {aliasing_onset:.3f} cycles/pixel",
                            f"Nyquist Frequency: {nyquist_freq:.3f} cycles/pixel",
                            f"Aliasing Level: {aliasing_level:.1%}"
                        ],
                        'annotations': {
                            'line_nyquist': {
                                'type': 'line',
                                'xMin': nyquist_freq,
                                'xMax': nyquist_freq,
                                'borderColor': 'rgba(231, 76, 60, 0.7)',
                                'borderWidth': 2,
                                'borderDash': [5, 5],
                                'label': {
                                    'content': 'Nyquist',
                                    'display': True,
                                    'position': 'start',
                                    'backgroundColor': 'rgba(231, 76, 60, 0.8)'
                                }
                            },
                            'line_aliasing_onset': {
                                'type': 'line',
                                'xMin': aliasing_onset,
                                'xMax': aliasing_onset,
                                'borderColor': 'rgba(241, 196, 15, 0.7)',
                                'borderWidth': 2,
                                'label': {
                                    'content': 'Aliasing Onset',
                                    'display': True,
                                    'position': 'end',
                                    'backgroundColor': 'rgba(241, 196, 15, 0.8)'
                                }
                            }
                        }
                    }

        # 3. Dynamic Range / OECF
        dr_result = kpi_results.get(KPIType.DYNAMIC_RANGE.value) or kpi_results.get('dynamic_range')
        if dr_result:
            dr_stops = dr_result.get('dynamic_range', 0.0)
            snr_max_data = dr_result.get('channel_analysis', {}).get('luminance', {})
            snr_max = snr_max_data.get('max_snr', 0.0)
            snr_y = dr_result.get('per_patch_snr_Y', []) or dr_result.get('per_patch_snr', [])

            summary_lines.append("▸ DYNAMIC RANGE & SNR ANALYSIS")
            summary_lines.append(f"  Dynamic Range: {dr_stops:.2f} stops")
            summary_lines.append(f"  Max SNR:       {snr_max:.2f} dB")
            if snr_y:
                 summary_lines.append(f"  Mean SNR:      {np.mean(snr_y):.2f} dB")
            summary_lines.append("")

            # Add OECF (Tonal Response) chart data
            tonal_response = dr_result.get('tonal_response', {})
            if tonal_response and tonal_response.get('measured_luminance'):
                measured_y = tonal_response.get('measured_luminance', [])
                indices = tonal_response.get('patch_indices', list(range(len(measured_y))))

                # Custom text for OECF
                oecf_custom_text = [
                    f"{chart_date}",
                    f"Dynamic Range: {dr_stops:.2f} stops",
                    f"Max SNR: {snr_max:.2f} dB",
                    f"Status: {status}"
                ]

                chart_data['oecf_tonal_response'] = {
                    'type': 'line',
                    'labels': [str(i) for i in indices],
                    'datasets': [{
                        'label': 'Measured Luminance',
                        'data': measured_y,
                        'borderColor': '#000000',
                        'backgroundColor': 'rgba(0, 0, 0, 0.1)',
                        'tension': 0.1,
                        'fill': False
                    }],
                    'axis_labels': {
                        'x': 'Patch Index (Bright → Dark)',
                        'y': 'Pixel Level (Normalized)'
                    },
                    'summary_values': {
                        'Dynamic Range': f'{dr_stops:.2f} stops',
                        'Max SNR': f'{snr_max:.2f} dB'
                    },
                    'custom_text': oecf_custom_text
                }

            # Add SNR chart data
            if snr_y:
                indices = list(range(len(snr_y)))

                # Custom text for SNR
                snr_ratio_custom_text = [
                    f"{chart_date}",
                    f"Max SNR: {snr_max:.2f} dB",
                    f"Mean SNR: {np.mean(snr_y):.2f} dB",
                    f"Status: {status}"
                ]

                chart_data['snr_ratio'] = {
                    'type': 'line',
                    'labels': [str(i) for i in indices],
                    'datasets': [{
                        'label': 'SNR (dB)',
                        'data': snr_y,
                        'borderColor': '#9b59b6',
                        'backgroundColor': 'rgba(155, 89, 182, 0.2)',
                        'tension': 0.1,
                        'fill': True
                    }],
                    'axis_labels': {
                        'x': 'Patch Index (Bright → Dark)',
                        'y': 'SNR (dB)'
                    },
                    'summary_values': {
                        'Max SNR': f'{snr_max:.2f} dB',
                        'Mean SNR': f'{np.mean(snr_y):.2f} dB'
                    },
                    'custom_text': snr_ratio_custom_text
                }

            # Add to details
            details = {
                'mtf50_mean': mtf50_value,
                'mtf20_mean': mtf20_value,
                'regions_count': len(per_region_mtf50),
                'dynamic_range': dr_stops,
                'snr_max': snr_max
            }
        else:
            details = {
                'mtf50_mean': mtf50_value,
                'mtf20_mean': mtf20_value,
                'regions_count': len(per_region_mtf50)
            }

        # --- Interpretation Guide ---
        summary_lines.append("════════════════════════════════════════════════════")
        summary_lines.append("▸ INTERPRETATION GUIDE")
        summary_lines.append("")
        summary_lines.append("1. MTF50 (Sharpness):")
        summary_lines.append("   - Spatial frequency where contrast drops to 50%.")
        summary_lines.append("   - Higher is better. Correlates with perceived sharpness.")
        summary_lines.append("   - >0.3 cycles/pixel is generally excellent.")
        summary_lines.append("")
        summary_lines.append("2. MTF20 (Resolution limit):")
        summary_lines.append("   - Spatial frequency where contrast drops to 20%.")
        summary_lines.append("   - Indicates resolution limit and detail retention.")
        summary_lines.append("")
        summary_lines.append("3. Dynamic Range (Stops):")
        summary_lines.append("   - Range of light intensities captured with SNR >= 1.0 (0 dB).")
        summary_lines.append("   - Higher stops = better ability to capture shadow/highlight details.")
        summary_lines.append("")
        summary_lines.append("4. Signal-to-Noise Ratio (SNR):")
        summary_lines.append("   - Measure of signal strength relative to noise (in dB).")
        summary_lines.append("   - >20 dB: High quality (clean image).")
        summary_lines.append("   - <0 dB: Signal indistinguishable from noise.")
        summary_lines.append("")
        summary_lines.append("5. OECF Tonal Response:")
        summary_lines.append("   - Relates pixel levels to scene luminance.")
        summary_lines.append("   - Linear response indicates correct gamma handling.")

        # Restructure chart_data into categories
        grouped_chart_keys = ['mtf_curve', 'mtf_per_region', 'oecf_tonal_response', 'snr_ratio', 'edge_spread_function', 'line_spread_function']
        # mtf_heatmap uses custom 'data' structure instead of 'labels'/'datasets', needs custom template support
        special_keys = ['edge_analysis_tabs', 'mtf_heatmap']

        # Filter function for valid chart data
        def filter_charts(charts_dict):
            return {k: v for k, v in charts_dict.items()
                    if v is not None and isinstance(v, dict) and 'labels' in v and 'datasets' in v}

        # Extract standard charts and filter them
        standard_charts = {}
        for key, val in chart_data.items():
            if key not in grouped_chart_keys and key not in special_keys:
                if val is not None and isinstance(val, dict) and 'labels' in val and 'datasets' in val:
                    standard_charts[key] = val

        chart_groups = [
            {
                'title': 'Sharpness Analysis',
                'charts': filter_charts({
                    'mtf_curve': chart_data.get('mtf_curve'),
                    'mtf_per_region': chart_data.get('mtf_per_region')
                })
            },
            {
                'title': 'OECF & SNR Analysis',
                'charts': filter_charts({
                    'oecf_tonal_response': chart_data.get('oecf_tonal_response'),
                    'snr_ratio': chart_data.get('snr_ratio')
                })
            },
            {
                'title': 'Legacy Edge Analysis',
                'charts': filter_charts({
                    'edge_spread_function': chart_data.get('edge_spread_function'),
                    'line_spread_function': chart_data.get('line_spread_function')
                })
            }
        ]
        # Remove empty chart groups
        chart_groups = [g for g in chart_groups if g['charts']]

        final_chart_data = {
            'standard_charts': standard_charts,
            'chart_groups': chart_groups,
            'edge_analysis_tabs': chart_data.get('edge_analysis_tabs'),
            'mtf_heatmap': chart_data.get('mtf_heatmap')  # Special heatmap visualization
        }

        return {
            'summary': "\n".join(summary_lines),
            'score': score,
            'details': details,
            'status': status,
            'chart_data': final_chart_data
        }
