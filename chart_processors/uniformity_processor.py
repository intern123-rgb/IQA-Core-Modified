#  chart_processors/uniformity_processor.py
"""
Uniformity Chart Processor.

Handles detection, KPI calculation, and visualization for
uniformity/flat field charts for analyzing sensor and lens uniformity.
"""

from typing import Dict, List, Any, Optional
from pathlib import Path
import numpy as np
import cv2
import datetime

from .base import ChartProcessor
from metrices import (
    KPIType,
    LuminanceUniformityCalculator,
    VignettingCalculator,
    ColorShadingCalculator,
    DefectivePixelCalculator,
    PRNUCalculator,
    UniformityProfileCalculator
)


class UniformityChartProcessor(ChartProcessor):
    """Processor for Uniformity/Flat Field charts."""

    def __init__(self, output_dir: Path, config: Optional[Dict[str, Any]] = None):
        """
        Initialize Uniformity processor.

        Args:
            output_dir: Directory to save output files
            config: Configuration dictionary
        """
        super().__init__(output_dir, config)

        # Initialize modular calculators (composition pattern)
        self.calculators = self._initialize_calculators()

        # Configuration
        self.gamma = self.config.get('gamma', 0.5)
        self.hot_pixel_threshold = self.config.get('hot_pixel_threshold', 252)
        self.dead_pixel_threshold = self.config.get('dead_pixel_threshold', 4)
        self.corner_size_percent = self.config.get('corner_size_percent', 2.0)

    def _initialize_calculators(self) -> Dict[KPIType, Any]:
        """
        Initialize all metric calculators for Uniformity chart type.

        Uses modular calculator architecture with separate calculators
        for each uniformity metric type.

        Returns:
            Dictionary mapping KPI types to calculator instances
        """
        gamma = self.config.get('gamma', 0.5)
        corner_size_percent = self.config.get('corner_size_percent', 2.0)
        hot_pixel_threshold = self.config.get('hot_pixel_threshold', 252)
        dead_pixel_threshold = self.config.get('dead_pixel_threshold', 4)

        return {
            KPIType.LUMINANCE_UNIFORMITY: LuminanceUniformityCalculator(
                corner_size_percent=corner_size_percent
            ),
            KPIType.VIGNETTING: VignettingCalculator(
                gamma=gamma,
                corner_size_percent=corner_size_percent
            ),
            KPIType.COLOR_SHADING: ColorShadingCalculator(
                corner_size_percent=corner_size_percent
            ),
            KPIType.DEFECTIVE_PIXELS: DefectivePixelCalculator(
                hot_pixel_threshold=hot_pixel_threshold,
                dead_pixel_threshold=dead_pixel_threshold
            ),
            KPIType.PRNU: PRNUCalculator(),
            KPIType.UNIFORMITY_PROFILE: UniformityProfileCalculator(num_patches=10),
        }

    def get_chart_type(self) -> str:
        """Return chart type identifier."""
        return "uniformity"

    def get_display_name(self) -> str:
        """Return human-readable name."""
        return "Uniformity / Flat Field"

    def get_description(self) -> str:
        """Return chart description."""
        return "Uniform field for analyzing sensor uniformity, vignetting, and defective pixels"

    def get_default_config(self) -> Dict[str, Any]:
        """Return default configuration."""
        return {
            'debug': False,
            'gamma': 0.5,
            'hot_pixel_threshold': 252,
            'dead_pixel_threshold': 4,
            'corner_size_percent': 2.0,
        }

    def get_supported_kpis(self) -> List[KPIType]:
        """Return supported KPI types."""
        return list(self.calculators.keys())

    def supports_manual_marking(self) -> bool:
        """Uniformity charts do not require manual marking."""
        return False

    def identify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Identify if the image is suitable for uniformity analysis.

        For uniformity charts (flat fields), we check:
        1. Image is reasonably uniform (low variance in center region)
        2. Image size is adequate

        Args:
            image: Input image (BGR)

        Returns:
            Identification result with confidence score
        """
        import cv2

        height, width = image.shape[:2]

        features = {
            'image_size': (width, height),
            'detection_method': 'uniformity_check',
        }

        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Analyze center region (50% of image)
        center_h = height // 4
        center_w = width // 4
        center_region = gray[center_h:3*center_h, center_w:3*center_w]

        # Calculate variance (uniform fields should have low variance)
        variance = center_region.var()
        features['center_variance'] = float(variance)

        # Calculate mean intensity
        mean_intensity = center_region.mean()
        features['mean_intensity'] = float(mean_intensity)

        # Calculate confidence based on uniformity
        confidence = 0.0

        # Image size check: should be at least 200x200
        if width >= 200 and height >= 200:
            confidence += 0.3

        # Uniformity check: low variance indicates uniform field
        # Typical uniform fields have variance < 100
        if variance < 50:
            confidence += 0.5
        elif variance < 100:
            confidence += 0.3
        elif variance < 200:
            confidence += 0.1

        # Intensity check: should not be too dark or too bright
        if 30 < mean_intensity < 225:
            confidence += 0.2

        # For uniformity charts, be permissive (they're hard to distinguish from regular images)
        # Default to medium-high confidence if basic checks pass
        if confidence >= 0.5:
            confidence = max(confidence, 0.75)
        else:
            confidence = 0.6  # Still allow processing

        # Always consider valid (uniformity can be analyzed on any image)
        is_valid = True

        return {
            'is_valid': is_valid,
            'confidence': confidence,
            'chart_type': self.get_chart_type(),
            'features': features,
        }

    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect uniform field region.

        For uniformity analysis, the entire image is the region of interest.
        Optionally crop borders if specified in config.

        Args:
            image: Input image (BGR)

        Returns:
            Detection result with full image as single region
        """
        height, width = image.shape[:2]

        # Optional border cropping
        crop_percent = self.config.get('crop_border_percent', 0)
        if crop_percent > 0:
            crop_pixels_h = int(height * crop_percent / 100)
            crop_pixels_w = int(width * crop_percent / 100)

            region = {
                'x': crop_pixels_w,
                'y': crop_pixels_h,
                'width': width - 2 * crop_pixels_w,
                'height': height - 2 * crop_pixels_h
            }
        else:
            region = {
                'x': 0,
                'y': 0,
                'width': width,
                'height': height
            }

        return {
            'roi': None,
            'regions': [region],
            'metadata': {
                'detection_method': 'full_image',
                'crop_border_percent': crop_percent,
                'image_size': (width, height)
            }
        }

    def calculate_kpis(self, image_path: str, regions: Any,
                      is_iq_analysis: bool = False) -> Dict[str, Any]:
        """
        Calculate Uniformity KPIs using modular composed calculators.

        Aggregates results from all individual calculators into a unified
        structure for backward compatibility with visualization.

        Args:
            image_path: Path to image file
            regions: Detected regions (not used for uniformity)
            is_iq_analysis: Return full analysis data if True

        Returns:
            Dictionary of KPI results
        """
        kpi_results = {}

        # Store image path for visualization
        kpi_results['_image_path'] = image_path

        # Load image for calculators
        try:
            # Use cv2 to load image (consistent with other processors)
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")

            # Convert BGR to RGB (calculators expect RGB)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"[Uniformity] Error loading image: {e}")
            return {}

        # Calculate all metrics using modular calculators
        individual_results = {}
        for kpi_type, calculator in self.calculators.items():
            try:
                # Calculators expect 'image' (numpy array) and 'patches' (can be None for uniformity)
                result = calculator.calculate(
                    image=image,
                    patches=None,
                    is_iq_analysis=is_iq_analysis
                )
                individual_results[kpi_type.value] = result
            except Exception as e:
                print(f"[Uniformity] Error calculating {kpi_type.value}: {e}")
                individual_results[kpi_type.value] = None

        if not is_iq_analysis:
            # Return individual scores for non-IQ analysis mode
            kpi_results.update(individual_results)
            return kpi_results

        # Aggregate results into unified structure for visualization
        # This maintains backward compatibility with existing visualization code
        kpi_results['uniformity'] = self._aggregate_uniformity_data(
            individual_results, image_path
        )

        # Also store individual results for reference
        kpi_results.update(individual_results)
        return kpi_results
    
   

    def _aggregate_uniformity_data(
        self,
        individual_results: Dict[str, Any],
        image_path: str
    ) -> Dict[str, Any]:
        """
        Aggregate individual calculator results into unified structure.

        This creates the data structure expected by the visualization module,
        maintaining backward compatibility.

        Args:
            individual_results: Results from individual calculators
            image_path: Path to image file

        Returns:
            Unified uniformity data structure
        """
        lum_data = individual_results.get('luminance_uniformity') or {}
        vig_data = individual_results.get('vignetting') or {}
        color_data = individual_results.get('color_shading') or {}
        defect_data = individual_results.get('defective_pixels') or {}
        prnu_data = individual_results.get('prnu') or {}
        profile_data = individual_results.get('uniformity_profile') or {}

        # Calculate overall uniformity score
        overall_score = self._calculate_overall_score(
            lum_data, vig_data, color_data, defect_data, prnu_data
        )

        # Build unified structure
        return {
            'summary': {
                'max_luminance': lum_data.get('max_value', 0),
                'corner_uniformity_percent': lum_data.get('corners', {}).get('worst_percent', 0),
                'edge_uniformity_percent': lum_data.get('edges', {}).get('mean_percent', 0),
                'vignetting_worst_fstop': vig_data.get('corners_fstop', {}).get('worst', 0),
                'color_shading_variation_percent': color_data.get('rg_ratio', {}).get('variation_percent', 0),
                'hot_pixel_count': defect_data.get('hot_pixels', {}).get('count', 0),
                'hot_pixel_percent': defect_data.get('hot_pixels', {}).get('percent', 0),
                'dead_pixel_count': defect_data.get('dead_pixels', {}).get('count', 0),
                'dead_pixel_percent': defect_data.get('dead_pixels', {}).get('percent', 0),
                'prnu_luminance_percent': prnu_data.get('prnu_y', 0),
                'overall_uniformity_score': overall_score
            },
            'luminance_analysis': lum_data,
            'vignetting_analysis': vig_data,
            'color_shading': color_data,
            'defective_pixels': defect_data,
            'spatial_nonuniformity': prnu_data,
            'uniformity_profiles': profile_data,
            'metadata': self._get_combined_metadata(lum_data, vig_data, defect_data)
        }

    def _calculate_overall_score(
        self,
        lum_data: Dict[str, Any],
        vig_data: Dict[str, Any],
        color_data: Dict[str, Any],
        defect_data: Dict[str, Any],
        prnu_data: Dict[str, Any]
    ) -> float:
        """
        Calculate overall uniformity score (0-100).

        Higher score = better uniformity
        """
        # Luminance uniformity component (40% weight)
        lum_score = lum_data.get('corners', {}).get('worst_percent', 0)

        # Vignetting component (20% weight) - convert f-stop loss to score
        vignetting_fstop = abs(vig_data.get('corners_fstop', {}).get('worst', 0))
        vig_score = max(0, 100 - vignetting_fstop * 10)

        # Color uniformity component (20% weight)
        color_variation = color_data.get('rg_ratio', {}).get('variation_percent', 0)
        color_score = max(0, 100 - color_variation)

        # Defective pixels component (10% weight)
        hot_percent = defect_data.get('hot_pixels', {}).get('percent', 0)
        dead_percent = defect_data.get('dead_pixels', {}).get('percent', 0)
        defect_percent = hot_percent + dead_percent
        defect_score = max(0, 100 - defect_percent * 100)

        # PRNU component (10% weight)
        prnu_y = prnu_data.get('prnu_y', 0)
        prnu_score = max(0, 100 - prnu_y)

        # Weighted average
        overall = (
            lum_score * 0.4 +
            vig_score * 0.2 +
            color_score * 0.2 +
            defect_score * 0.1 +
            prnu_score * 0.1
        )

        return float(overall)

    def _get_combined_metadata(
        self,
        lum_data: Dict[str, Any],
        vig_data: Dict[str, Any],
        defect_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Combine metadata from individual calculators."""
        lum_meta = lum_data.get('metadata', {})
        vig_meta = vig_data.get('metadata', {})
        defect_meta = defect_data.get('metadata', {})

        return {
            'image_size': lum_meta.get('image_size', (0, 0)),
            'bit_depth': defect_meta.get('bit_depth', 8),
            'gamma': vig_meta.get('gamma', self.gamma),
            'hot_pixel_threshold': self.hot_pixel_threshold,
            'dead_pixel_threshold': self.dead_pixel_threshold,
            'corner_size_percent': self.corner_size_percent,
            'corner_size_pixels': lum_meta.get('corner_size_pixels', 0)
        }
    
    def subsample_matrix(self, matrix, max_size=32):
        """
        Subsample a 2D matrix to a maximum size for display.
        
        Args:
            matrix: 2D numpy array or list
            max_size: Maximum dimension for display
            
        Returns:
            Subsampled 2D list
        """
        if matrix is None or matrix.size == 0:
            return []
            
        matrix = np.array(matrix)
        h, w = matrix.shape
        
        # Calculate subsample factors
        subsample_h = max(1, h // max_size)
        subsample_w = max(1, w // max_size)
        
        # Subsample
        subsampled = matrix[::subsample_h, ::subsample_w]
        
        # Ensure we don't exceed max_size
        if subsampled.shape[0] > max_size:
            subsampled = subsampled[:max_size]
        if subsampled.shape[1] > max_size:
            subsampled = subsampled[:, :max_size]
            
        return subsampled.tolist()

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

        uniformity_data = kpi_results.get('uniformity', {})
        summary_data = uniformity_data.get('summary', {})
        metadata = uniformity_data.get('metadata', {})
        lum_analysis = uniformity_data.get('luminance_analysis', {})
        vig_analysis = uniformity_data.get('vignetting_analysis', {})
        color_shading = uniformity_data.get('color_shading', {})
        defective_pixels = uniformity_data.get('defective_pixels', {})

        score = summary_data.get('overall_uniformity_score', 0)

        # --- Detailed Summary Generation (Ported from viz_uniformity.py) ---
        summary_lines.append("═══ UNIFORMITY ANALYSIS SUMMARY ═══")
        summary_lines.append("")

        summary_lines.append("▸ LUMINANCE UNIFORMITY")
        summary_lines.append(f"  Max Luminance: {summary_data.get('max_luminance', 0):.3f}")
        summary_lines.append(f"  Corner Uniformity: {summary_data.get('corner_uniformity_percent', 0):.1f}%")
        summary_lines.append(f"  Edge Uniformity: {summary_data.get('edge_uniformity_percent', 0):.1f}%")
        summary_lines.append(f"  Center: {lum_analysis.get('center', 0):.3f}")
        summary_lines.append("")

        summary_lines.append("▸ VIGNETTING (LIGHT FALLOFF)")
        vig_fstop = summary_data.get('vignetting_worst_fstop', 0)
        summary_lines.append(f"  Worst Corner: {vig_fstop:.2f} f-stops")
        summary_lines.append(f"  Mean Corner: {vig_analysis.get('corners_fstop', {}).get('mean', 0):.2f} f-stops")
        summary_lines.append(f"  Mean Edge: {vig_analysis.get('edges_fstop', {}).get('mean', 0):.2f} f-stops")
        summary_lines.append(f"  Gamma: {vig_analysis.get('gamma', 0):.2f}")
        summary_lines.append("")

        summary_lines.append("▸ COLOR SHADING")
        color_var = summary_data.get('color_shading_variation_percent', 0)
        summary_lines.append(f"  R/G Variation: {color_var:.1f}%")
        summary_lines.append(f"  R/G Center: {color_shading.get('rg_ratio', {}).get('center', 0):.3f}")
        summary_lines.append(f"  B/G Center: {color_shading.get('bg_ratio', {}).get('center', 0):.3f}")
        summary_lines.append("")

        summary_lines.append("▸ DEFECTIVE PIXELS")
        hot_pixels = summary_data.get('hot_pixel_count', 0)
        dead_pixels = summary_data.get('dead_pixel_count', 0)
        summary_lines.append(f"  Hot Pixels: {hot_pixels} ({summary_data.get('hot_pixel_percent', 0):.4f}%)")
        summary_lines.append(f"  Dead Pixels: {dead_pixels} ({summary_data.get('dead_pixel_percent', 0):.4f}%)")
        summary_lines.append("")

        summary_lines.append("▸ SPATIAL NON-UNIFORMITY (PRNU)")
        summary_lines.append(f"  Luminance: {summary_data.get('prnu_luminance_percent', 0):.2f}%")
        summary_lines.append("")

        summary_lines.append("▸ OVERALL UNIFORMITY SCORE")
        summary_lines.append(f"  Score: {score:.1f} / 100")
        summary_lines.append("")

        if metadata:
            summary_lines.append(f"Image Size: {metadata.get('image_size', (0,0))[0]} × {metadata.get('image_size', (0,0))[1]}")
            summary_lines.append(f"Bit Depth: {metadata.get('bit_depth', 'N/A')}-bit")

        # Determine Status
        if score < 60:
            status = "FAIL"
        elif score < 80:
            status = "WARNING"

        # Prepare Chart Data
        chart_data = {
            'profiles': None
        }

        # --- Luminance Uniformity Map (Interactive Heatmap) ---
        if 'smoothed_map' in lum_analysis and lum_analysis.get('max_value', 0) > 0:
            smoothed = lum_analysis['smoothed_map']
            normalized = (np.array(smoothed) / lum_analysis['max_value'])
            subsampled = self.subsample_matrix(normalized, max_size=32)

            chart_data['luminance_uniformity_map'] = {
                'type': 'heatmap',
                'render_mode': 'matrix',
                'title': 'Luminance Uniformity Map',
                'data': subsampled,  # Subsampled 2D array
                'colorscale': {
                    'min': 0,
                    'max': 1,
                    'colors': ['#000000', '#ffffff']
                },
                'axis_labels': {'x': 'X (pixels)', 'y': 'Y (pixels)'},
                'summary_values': {
                    'Center': f"{lum_analysis.get('center', 0):.3f}",
                    'Corner Worst': f"{summary_data.get('corner_uniformity_percent', 0):.1f}%"
                },
                'custom_text': [chart_date, 'Normalized to max luminance']
            }
            
        # --- Vignetting Map (f-stop Heatmap) ---
        if 'fstop_map' in vig_analysis:
            fstop_data = np.array(vig_analysis['fstop_map'])
            subsampled = self.subsample_matrix(fstop_data, max_size=32)
            
            chart_data['vignetting_map'] = {
                'type': 'heatmap',
                'title': 'Vignetting (Light Falloff)',
                'data': subsampled,  # Subsampled 2D array
                'colorscale': {
                    'min': -4,
                    'max': 0,
                    'colors': ['#2c3e50', '#f39c12', '#e74c3c']
                },
                'axis_labels': {'x': 'X (pixels)', 'y': 'Y (pixels)'},
                'summary_values': {
                    'Worst Corner': f"{vig_fstop:.2f} f-stops",
                    'Gamma': f"{vig_analysis.get('gamma', 0):.2f}"
                },
                'custom_text': [chart_date, '0 = no loss, negative = falloff']
            }

        # --- Color Shading (R/G Ratio Heatmap) ---
        rg_ratio = color_shading.get('rg_ratio', {})
        if 'map' in rg_ratio:
            rg_data = np.array(rg_ratio['map'])
            subsampled = self.subsample_matrix(rg_data, max_size=32)
            
            chart_data['color_shading_rg'] = {
                'type': 'heatmap',
                'title': 'Color Shading (R/G Ratio)',
                'data': subsampled,  # Subsampled 2D array
                'colorscale': {
                    'min': 0.8,
                    'max': 1.2,
                    'colors': ['#3498db', '#ecf0f1', '#e74c3c']
                },
                'axis_labels': {'x': 'X (pixels)', 'y': 'Y (pixels)'},
                'summary_values': {
                    'Center': f"{rg_ratio.get('center', 0):.3f}",
                    'Variation': f"{rg_ratio.get('variation_percent', 0):.1f}%"
                },
                'custom_text': [chart_date, '1.0 = ideal color balance']
            }

        # --- Defective Pixel Map ---
        img_w, img_h = metadata.get('image_size', (0, 0))
        img_w, img_h = int(img_w), int(img_h)
        if img_w > 0 and img_h > 0:
            # Create a 32x32 grid for display
            grid_size = 32
            defect_grid = np.zeros((grid_size, grid_size), dtype=int)
            
            # Scale factors
            scale_x = grid_size / img_w
            scale_y = grid_size / img_h
            
            # Mark hot pixels
            for x, y in defective_pixels.get('hot_pixels', {}).get('locations', []):
                grid_x = int(x * scale_x)
                grid_y = int(y * scale_y)
                if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                    defect_grid[grid_y, grid_x] = 1  # Hot
            
            # Mark dead pixels (takes precedence)
            for x, y in defective_pixels.get('dead_pixels', {}).get('locations', []):
                grid_x = int(x * scale_x)
                grid_y = int(y * scale_y)
                if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                    defect_grid[grid_y, grid_x] = 2  # Dead

            chart_data['defective_pixel_map'] = {
                'type': 'heatmap',
                'title': 'Defective Pixel Map',
                'data': defect_grid.tolist(),  # 32x32 grid
                'colorscale': {
                    'min': 0,
                    'max': 2,
                    'colors': ['#2ecc71', '#e74c3c', '#3498db']
                },
                'axis_labels': {'x': 'X (pixels)', 'y': 'Y (pixels)'},
                'summary_values': {
                    'Hot': defective_pixels.get('hot_pixels', {}).get('count', 0),
                    'Dead': defective_pixels.get('dead_pixels', {}).get('count', 0)
                },
                'custom_text': [chart_date, 'Green=OK, Red=Hot, Blue=Dead']
            }

        profiles = uniformity_data.get('uniformity_profiles', {})
        if profiles:
            # Extract luminance profiles (Y channel)
            diag_ul_lr = profiles.get('diagonal_ul_lr', {}).get('Y', [])
            diag_ll_ur = profiles.get('diagonal_ll_ur', {}).get('Y', [])
            horiz_center = profiles.get('horizontal_center', {}).get('Y', [])
            vert_center = profiles.get('vertical_center', {}).get('Y', [])

            if diag_ul_lr:
                # Annotations for Profiles
                profile_annotations = {
                     'line_ideal': {
                        'type': 'line',
                        'yMin': 1.0,
                        'yMax': 1.0,
                        'borderColor': '#2ecc71',
                        'borderWidth': 2,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'Ideal (100%)',
                            'display': True,
                            'position': 'end',
                            'backgroundColor': 'rgba(46, 204, 113, 0.8)',
                            'color': 'white'
                        }
                    },
                    'line_limit': {
                        'type': 'line',
                        'yMin': 0.6,
                        'yMax': 0.6,
                        'borderColor': '#e74c3c',
                        'borderWidth': 1,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'Limit (60%)',
                            'display': True,
                            'position': 'end',
                            'backgroundColor': 'rgba(231, 76, 60, 0.8)',
                            'color': 'white'
                        }
                    }
                }

                uniformity_custom_text = [
                    f"{chart_date}",
                    f"Vignetting: {vig_fstop:.2f} stops",
                    f"Hot/Dead Pixels: {hot_pixels + dead_pixels}",
                    f"Corner Uniformity: {summary_data.get('corner_uniformity_percent', 0):.1f}%"
                ]

                chart_data['profiles'] = {
                    'type': 'line',
                    'title': 'Luminance Uniformity Profiles',
                    'labels': list(range(len(diag_ul_lr))),
                    'datasets': [
                        {'label': 'Diagonal (UL-LR)', 'data': diag_ul_lr, 'borderColor': '#FF6B6B', 'tension': 0.1, 'fill': False},
                        {'label': 'Diagonal (LL-UR)', 'data': diag_ll_ur, 'borderColor': '#4ECDC4', 'tension': 0.1, 'fill': False},
                        {'label': 'Horizontal', 'data': horiz_center, 'borderColor': '#45B7D1', 'tension': 0.1, 'fill': False},
                        {'label': 'Vertical', 'data': vert_center, 'borderColor': '#95A5A6', 'tension': 0.1, 'fill': False}
                    ],
                    'axis_labels': {
                        'x': 'Position (pixels)',
                        'y': 'Luminance (Normalized)'
                    },
                    'summary_values': {
                        'Score': f'{score:.1f}/100',
                        'Vignetting': f'{vig_fstop:.2f} f-stops',
                        'Defects': str(hot_pixels + dead_pixels)
                    },
                    'annotations': profile_annotations,
                    'custom_text': uniformity_custom_text
                }

        # Enhanced PRNU Visualization (Imatest-style spatial non-uniformity analysis)
        # Use spatial_nonuniformity from the unified structure - now includes spatial_map from PRNU calculator
        prnu_data = uniformity_data.get('spatial_nonuniformity', {})
        prnu_luminance = summary_data.get('prnu_luminance_percent', 0)

        # Get spatial map directly from PRNU calculator (new feature)
        prnu_map = prnu_data.get('spatial_map', [])
        max_deviation = prnu_data.get('max_deviation', 0)

        if prnu_map and len(prnu_map) > 0:
            max_val = max_deviation if max_deviation > 0 else (max(max(row) for row in prnu_map) if prnu_map else 1)
            chart_data['prnu_heatmap'] = {
                'type': 'heatmap',
                'title': 'PRNU Spatial Distribution',
                'data': prnu_map,  # Already 2D array (8x8)
                'colorscale': {
                    'min': 0,
                    'max': max_val,
                    'colors': ['#2ecc71', '#f1c40f', '#e74c3c']  # Green to Red
                },
                'axis_labels': {
                    'x': 'X Position',
                    'y': 'Y Position'
                },
                'summary_values': {
                    'PRNU': f'{prnu_luminance:.2f}%',
                    'Max Deviation': f'{max_val:.2f}%',
                    'Mean Deviation': f'{prnu_data.get("mean", 0):.2f}%',
                    'Std Dev': f'{prnu_data.get("std_dev", 0):.2f}%'
                },
                'custom_text': [
                    f"{chart_date}",
                    f"PRNU: {prnu_luminance:.2f}%",
                    f"Grid: {prnu_data.get('grid_size', 8)}x{prnu_data.get('grid_size', 8)}",
                    "Green=Uniform, Red=Non-uniform"
                ]
            }

        # PRNU histogram/distribution
        prnu_histogram = prnu_data.get('histogram', {})
        if prnu_histogram.get('bins') and prnu_histogram.get('counts'):
            chart_data['prnu_histogram'] = {
                'type': 'bar',
                'title': 'PRNU Distribution',
                'labels': [f"{b:.2f}" for b in prnu_histogram['bins']],
                'datasets': [{
                    'label': 'Pixel Count',
                    'data': prnu_histogram['counts'],
                    'backgroundColor': 'rgba(52, 152, 219, 0.6)',
                    'borderColor': 'rgba(52, 152, 219, 1)',
                    'borderWidth': 1
                }],
                'axis_labels': {
                    'x': 'Deviation from Mean (%)',
                    'y': 'Pixel Count'
                },
                'summary_values': {
                    'Mean': f'{prnu_data.get("mean", 0):.3f}',
                    'Std Dev': f'{prnu_data.get("std_dev", 0):.3f}%'
                },
                'custom_text': [
                    f"{chart_date}",
                    f"PRNU: {prnu_luminance:.2f}%",
                    f"Std Dev: {prnu_data.get('std_dev', 0):.3f}%"
                ]
            }

        # PRNU per-channel analysis
        prnu_channels = prnu_data.get('per_channel', {})
        if prnu_channels:
            prnu_r = prnu_channels.get('R', 0)
            prnu_g = prnu_channels.get('G', 0)
            prnu_b = prnu_channels.get('B', 0)
            prnu_y = prnu_channels.get('Y', prnu_luminance)

            chart_data['prnu_channels'] = {
                'type': 'bar',
                'title': 'PRNU by Channel',
                'labels': ['Red', 'Green', 'Blue', 'Luminance'],
                'datasets': [{
                    'label': 'PRNU (%)',
                    'data': [prnu_r, prnu_g, prnu_b, prnu_y],
                    'backgroundColor': [
                        'rgba(255, 107, 107, 0.6)',
                        'rgba(78, 205, 196, 0.6)',
                        'rgba(69, 183, 209, 0.6)',
                        'rgba(149, 165, 166, 0.6)'
                    ],
                    'borderColor': [
                        'rgba(255, 107, 107, 1)',
                        'rgba(78, 205, 196, 1)',
                        'rgba(69, 183, 209, 1)',
                        'rgba(149, 165, 166, 1)'
                    ],
                    'borderWidth': 1
                }],
                'axis_labels': {
                    'x': 'Channel',
                    'y': 'PRNU (%)'
                },
                'summary_values': {
                    'R': f'{prnu_r:.2f}%',
                    'G': f'{prnu_g:.2f}%',
                    'B': f'{prnu_b:.2f}%',
                    'Y': f'{prnu_y:.2f}%'
                },
                'custom_text': [
                    f"{chart_date}",
                    "Photo Response Non-Uniformity by Channel"
                ],
                'annotations': {
                    'line_limit': {
                        'type': 'line',
                        'yMin': 1.5,
                        'yMax': 1.5,
                        'borderColor': 'rgba(231, 76, 60, 0.7)',
                        'borderWidth': 2,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'Typical Limit (1.5%)',
                            'display': True,
                            'position': 'end'
                        }
                    }
                }
            }

        # Ideal Uniformity Reference Overlay (Imatest-style comparison)
        # Create a chart showing measured vs ideal uniformity profiles
        if profiles and diag_ul_lr:
            # Create ideal (flat) reference at 1.0
            ideal_profile = [1.0] * len(diag_ul_lr)

            # Calculate deviation from ideal
            deviation_ul_lr = [abs(v - 1.0) * 100 for v in diag_ul_lr]
            deviation_ll_ur = [abs(v - 1.0) * 100 for v in diag_ll_ur] if diag_ll_ur else []
            deviation_horiz = [abs(v - 1.0) * 100 for v in horiz_center] if horiz_center else []
            deviation_vert = [abs(v - 1.0) * 100 for v in vert_center] if vert_center else []

            chart_data['uniformity_with_ideal'] = {
                'type': 'line',
                'title': 'Uniformity vs Ideal Reference',
                'labels': list(range(len(diag_ul_lr))),
                'datasets': [
                    {
                        'label': 'Ideal (100%)',
                        'data': ideal_profile,
                        'borderColor': '#2ecc71',
                        'borderWidth': 3,
                        'borderDash': [10, 5],
                        'tension': 0,
                        'fill': False,
                        'pointRadius': 0
                    },
                    {
                        'label': 'Diagonal (UL-LR)',
                        'data': diag_ul_lr,
                        'borderColor': '#FF6B6B',
                        'tension': 0.1,
                        'fill': {
                            'target': 0,  # Fill to first dataset (ideal)
                            'above': 'rgba(255, 107, 107, 0.1)',
                            'below': 'rgba(255, 107, 107, 0.1)'
                        }
                    },
                    {
                        'label': 'Horizontal',
                        'data': horiz_center,
                        'borderColor': '#45B7D1',
                        'tension': 0.1,
                        'fill': False
                    }
                ],
                'axis_labels': {
                    'x': 'Position (pixels)',
                    'y': 'Luminance (Normalized to Center)'
                },
                'summary_values': {
                    'Max Deviation': f'{max(deviation_ul_lr):.1f}%' if deviation_ul_lr else 'N/A',
                    'Mean Deviation': f'{sum(deviation_ul_lr)/len(deviation_ul_lr):.1f}%' if deviation_ul_lr else 'N/A'
                },
                'custom_text': [
                    f"{chart_date}",
                    "Shaded area shows deviation from ideal",
                    f"Max Deviation: {max(deviation_ul_lr):.1f}%" if deviation_ul_lr else ""
                ]
            }

            # Deviation magnitude chart
            chart_data['uniformity_deviation'] = {
                'type': 'line',
                'title': 'Uniformity Deviation from Ideal',
                'labels': list(range(len(deviation_ul_lr))),
                'datasets': [
                    {
                        'label': 'Diagonal (UL-LR)',
                        'data': deviation_ul_lr,
                        'borderColor': '#FF6B6B',
                        'backgroundColor': 'rgba(255, 107, 107, 0.2)',
                        'tension': 0.1,
                        'fill': True
                    },
                    {
                        'label': 'Diagonal (LL-UR)',
                        'data': deviation_ll_ur,
                        'borderColor': '#4ECDC4',
                        'tension': 0.1,
                        'fill': False
                    },
                    {
                        'label': 'Horizontal',
                        'data': deviation_horiz,
                        'borderColor': '#45B7D1',
                        'tension': 0.1,
                        'fill': False
                    },
                    {
                        'label': 'Vertical',
                        'data': deviation_vert,
                        'borderColor': '#95A5A6',
                        'tension': 0.1,
                        'fill': False
                    }
                ],
                'axis_labels': {
                    'x': 'Position (pixels)',
                    'y': 'Deviation from Ideal (%)'
                },
                'summary_values': {
                    'Max': f'{max(deviation_ul_lr):.1f}%' if deviation_ul_lr else 'N/A',
                    'Vignetting': f'{vig_fstop:.2f} f-stops'
                },
                'custom_text': [
                    f"{chart_date}",
                    f"Vignetting: {vig_fstop:.2f} f-stops",
                    "Lower values = better uniformity"
                ],
                'annotations': {
                    'line_acceptable': {
                        'type': 'line',
                        'yMin': 20,
                        'yMax': 20,
                        'borderColor': 'rgba(241, 196, 15, 0.7)',
                        'borderWidth': 2,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'Acceptable (20%)',
                            'display': True,
                            'position': 'end'
                        }
                    },
                    'line_limit': {
                        'type': 'line',
                        'yMin': 40,
                        'yMax': 40,
                        'borderColor': 'rgba(231, 76, 60, 0.7)',
                        'borderWidth': 2,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'Limit (40%)',
                            'display': True,
                            'position': 'end'
                        }
                    }
                }
            }

        # IMPORTANT:
        # Heatmaps (Chart.js matrix plugin) require data as {x, y, v} cells
        # NOT 2D arrays 
        # to labels/datasets format (Chart.js standard).
        # They are rendered separately using matrix/heatmap renderers.

        def filter_charts(charts_dict):
            filtered = {}
            for k, v in charts_dict.items():
                if not isinstance(v, dict):
                    continue
                chart_type = v.get('type')
                if chart_type in ['line', 'bar'] and 'labels' in v and 'datasets' in v:
                    filtered[k] = v
                elif chart_type == 'heatmap' and 'data' in v:
                    filtered[k] = v
            return filtered

        filtered_charts = filter_charts(chart_data)
        chart_groups = []

        # Extract heatmaps for separate rendering
        heatmaps = {}
        line_bar_charts = {}

        for k, v in filtered_charts.items():
            if v.get('type') == 'heatmap':
                heatmaps[k] = v
            else:
                line_bar_charts[k] = v

        if line_bar_charts:
            # Profile / line / bar charts group
            chart_groups.append({
                'title': 'Uniformity Profiles & Analysis',
                'charts': line_bar_charts
            })

        final_chart_data = {
            'standard_charts': {},
            'chart_groups': chart_groups,
        }

        # Add heatmaps separately for template rendering
        final_chart_data.update(heatmaps)

        return {
            'summary': "\n".join(summary_lines),
            'score': score,
            'details': {
                'vignetting_fstop': vig_fstop,
                'color_variation': color_var,
                'defects_count': hot_pixels + dead_pixels,
                'corner_uniformity': summary_data.get('corner_uniformity_percent', 0)
            },
            'status': status,
            'chart_data': final_chart_data
        }
