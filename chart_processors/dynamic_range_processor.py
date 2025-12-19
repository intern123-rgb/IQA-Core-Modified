"""
Dynamic Range Chart Processor.

Handles detection, KPI calculation, and visualization for
Dynamic Range/HDR charts (DR36, ITLDR36, etc.).
"""

from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import numpy as np
import cv2
import datetime

from .base import ChartProcessor
from .detection_utils import BoundingBox, convert_boxes_to_patches, BaseDetectionMixin, create_axis_aligned_box
from metrices import KPIType, DynamicRangeCalculator


class DynamicRangeChartProcessor(ChartProcessor, BaseDetectionMixin):
    """Processor for Dynamic Range/HDR charts."""

    def __init__(self, output_dir: Path, config: Optional[Dict[str, Any]] = None):
        """
        Initialize Dynamic Range processor.

        Args:
            output_dir: Directory to save output files
            config: Configuration dictionary (can include 'enable_manual_marking')
        """
        ChartProcessor.__init__(self, output_dir, config)
        BaseDetectionMixin.__init__(self)

        # Detection parameters
        self.debug = self.config.get('debug', False)

        # Initialize modular calculators (composition pattern)
        self.calculators = self._initialize_calculators()

        # Manual marking configuration
        self.enable_manual_marking = self.config.get('enable_manual_marking', False)
        self.num_patches = self.config.get('num_patches', 36)

    def _initialize_calculators(self) -> Dict[KPIType, Any]:
        """
        Initialize all metric calculators for Dynamic Range chart type.

        Returns:
            Dictionary mapping KPI types to calculator instances
        """
        return {
            KPIType.DYNAMIC_RANGE: DynamicRangeCalculator(),
        }

    def get_chart_type(self) -> str:
        """Return chart type identifier."""
        return "dynamic_range"

    def get_display_name(self) -> str:
        """Return human-readable name."""
        return "Dynamic Range / HDR"

    def get_description(self) -> str:
        """Return chart description."""
        return "Grayscale step chart for dynamic range testing (DR36, ITLDR36, etc.)"

    def get_default_config(self) -> Dict[str, Any]:
        """Return default configuration."""
        return {
            'debug': False,
            'enable_manual_marking': False,
            'num_patches': 36,
        }

    def get_supported_kpis(self) -> List[KPIType]:
        """Return supported KPI types."""
        return list(self.calculators.keys())

    def supports_manual_marking(self) -> bool:
        """Dynamic Range charts support manual marking."""
        return True

    # ==================== Detection Methods ====================

    def _detect_chart_boundary(self, image: np.ndarray) -> Optional[BoundingBox]:
        """
        Detect the main chart boundary, excluding registration marks and labels.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            BoundingBox of the chart region, or None if not found
        """
        gray = self._preprocess_image(image)
        h, w = gray.shape

        # Apply binary thresholding to find dark regions
        _, binary = cv2.threshold(gray, 0, 255,cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Find the largest rectangular contour (likely the chart)
        max_area = 0
        best_rect = None

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_area and area > (h * w * 0.1):  # At least 10% of image
                x, y, cw, ch = cv2.boundingRect(contour)
                # Check if it's reasonably rectangular
                aspect_ratio = cw / ch if ch > 0 else 0
                if 0.5 < aspect_ratio < 2.0:  # Reasonable aspect ratio
                    max_area = area
                    best_rect = (x, y, cw, ch)

        if best_rect:
            x, y, cw, ch = best_rect
            return create_axis_aligned_box(x1=x,y1=y,x2=x + cw,y2=y + ch,confidence=0.95,label="Chart")

        return None

    def _detect_patches(self, image: np.ndarray,
                    num_patches: int = 36,
                    grid_layout: Optional[Tuple[int, int]] = None) -> List[BoundingBox]:
        """
        Detect grayscale patches in dynamic range chart using image processing.

        Args:
            image: Input image (BGR or grayscale)
            num_patches: Expected number of patches (36 for DR36, 21/26 for Xyla)
            grid_layout: Optional (rows, cols) layout. Auto-detected if None

        Returns:
            List of BoundingBox objects for patches
        """
        gray = self._preprocess_image(image)
        h, w = gray.shape

        # -------------------- Chart boundary detection --------------------
        chart_box = self._detect_chart_boundary(image)
        if chart_box:
            x, y, cw, ch = chart_box.x, chart_box.y, chart_box.width, chart_box.height
            gray = gray[y:y + ch, x:x + cw]
            offset_x, offset_y = x, y
        else:
            offset_x, offset_y = 0, 0
            cw, ch = w, h

        # -------------------- ROI tightening (CRITICAL FIX) --------------------
        # Keep only mid-tones (removes dark background + bright central disk)
        p_low, p_high = np.percentile(gray, [5, 95])
        lower = int(max(10, p_low))
        upper = int(min(245, p_high))
        mid_mask = cv2.inRange(gray, lower, upper)

        ys, xs = np.where(mid_mask > 0)
        if len(xs) > 0 and len(ys) > 0:
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())

            pad_x = int((x_max - x_min) * 0.03)
            pad_y = int((y_max - y_min) * 0.03)

            x_min = max(0, x_min - pad_x)
            y_min = max(0, y_min - pad_y)
            x_max = min(gray.shape[1] - 1, x_max + pad_x)
            y_max = min(gray.shape[0] - 1, y_max + pad_y)

            gray = gray[y_min:y_max, x_min:x_max]
            offset_x += x_min
            offset_y += y_min
            cw = x_max - x_min
            ch = y_max - y_min

        # -------------------- Grid layout --------------------
        if grid_layout is None:
            if num_patches == 36:
                grid_layout = (6, 6)
            elif num_patches == 21:
                grid_layout = (3, 7)
            elif num_patches == 26:
                grid_layout = (2, 13)
            else:
                rows = int(np.sqrt(num_patches))
                cols = (num_patches + rows - 1) // rows
                grid_layout = (rows, cols)

        rows, cols = grid_layout

        # -------------------- Grid geometry (tightened) --------------------
        margin_x = int(cw * 0.15)
        margin_y = int(ch * 0.15)

        usable_width = max(1, cw - 2 * margin_x)
        usable_height = max(1, ch - 2 * margin_y)

        patch_width = usable_width // cols
        patch_height = usable_height // rows

        patches = []

        # Chart center (used to skip circular target)
        center_x = offset_x + cw // 2
        center_y = offset_y + ch // 2
        skip_radius = min(cw, ch) * 0.18

        # -------------------- Patch generation --------------------
        for row in range(rows):
            for col in range(cols):
                if len(patches) >= num_patches:
                    break

                x = margin_x + col * patch_width
                y = margin_y + row * patch_height

                inner_margin_x = int(patch_width * 0.25)
                inner_margin_y = int(patch_height * 0.25)

                x1 = offset_x + x + inner_margin_x
                y1 = offset_y + y + inner_margin_y
                x2 = x1 + patch_width - 2 * inner_margin_x
                y2 = y1 + patch_height - 2 * inner_margin_y

                # Skip patches overlapping central circular target
                pcx = (x1 + x2) // 2
                pcy = (y1 + y2) // 2
                if np.hypot(pcx - center_x, pcy - center_y) < skip_radius:
                    max_shrink_x = (x2 - x1) // 2 - 3
                    max_shrink_y = (y2 - y1) // 2 - 3
                    shrink = int(min(patch_width, patch_height) * 0.3)
                    shrink = max(0, min(shrink, max_shrink_x, max_shrink_y))
                    x1 += shrink; y1 += shrink
                    x2 -= shrink; y2 -= shrink
                    
                min_size = 6  # px (tune)
                if (x2 - x1) < min_size or (y2 - y1) < min_size:
                    continue

                patch = create_axis_aligned_box(
                    x1, y1, x2, y2,
                    confidence=0.9,
                    label=f"DR_Patch_{len(patches):02d}"
                )
                patches.append(patch)

        def patch_mean_luminance(p: BoundingBox) -> float:
            x1 = int(p.x)
            y1 = int(p.y)

            # Prefer explicit x2/y2 if present
            if hasattr(p, "x2") and hasattr(p, "y2"):
                x2 = int(p.x2)
                y2 = int(p.y2)
            else:
                x2 = int(p.x + p.width)
                y2 = int(p.y + p.height)

            x1 = max(0, min(x1, image.shape[1] - 1))
            y1 = max(0, min(y1, image.shape[0] - 1))
            x2 = max(x1 + 1, min(x2, image.shape[1]))
            y2 = max(y1 + 1, min(y2, image.shape[0]))

            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.0

            return float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))

        patches = sorted(patches, key=patch_mean_luminance, reverse=True)        
        return patches

    def identify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Identify Dynamic Range chart using photometric characteristics.
        Dynamic Range charts should NOT use semantic (DINO) identification.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32) / 255.0

        min_l = float(np.min(gray))
        max_l = float(np.max(gray))
        std_l = float(np.std(gray))

        luminance_range = max_l - min_l

        # Heuristic thresholds
        is_valid = luminance_range > 0.35 and std_l > 0.05

        # Confidence scaled by luminance range
        confidence = min(1.0, max(0.0, (luminance_range - 0.35) / 0.55))

        return {
            'chart_type': self.get_chart_type(),
            'is_valid': is_valid,             
            'confidence': confidence if is_valid else 0.0,
            'features': {
                'method': 'photometric',
                'luminance_range': luminance_range,
                'luminance_std': std_l
            }
        }

    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect Dynamic Range patches using SIFT-RANSAC.

        Args:
            image: Input image (BGR)

        Returns:
            Detection result with patches
        """
        if self.enable_manual_marking:
            print(f"[DR] Using manual ROI marking for {self.num_patches} patches...")
            result = self.manual_mark_regions(image)
            return {
                'roi': None,
                'regions': result.get('regions', []),
                'metadata': {
                    'num_patches': self.num_patches,
                    'detection_method': 'manual',
                }
            }

        # Use SIFT-RANSAC detection for 36-patch chart (no fallback)
        if self.num_patches == 36:
            from .sift_detection_utils import warp_patches_with_sift_ransac

            project_root = Path(__file__).resolve().parents[1]
            ref_path = str(project_root / "reference_data" / "itldr36_2.jpg")
            patches_json_path = str(project_root / "reference_data" / "chart_patches_itldr36.json")

            if not Path(ref_path).exists():
                raise FileNotFoundError(f"Reference image not found: {ref_path}")
            if not Path(patches_json_path).exists():
                raise FileNotFoundError(f"Patches JSON not found: {patches_json_path}")

            print(f"[DR] Using SIFT-RANSAC detection...")
            regions = warp_patches_with_sift_ransac(
                target_image=image,
                ref_image_path=ref_path,
                patches_json_path=patches_json_path,
                debug=self.debug
            )

            if len(regions) != self.num_patches:
                print(f"[DR] WARNING: SIFT-RANSAC found {len(regions)} regions (expected {self.num_patches})")
                print("[DR] Falling back to grid-based patch detection...")
                regions = self._detect_patches(image, num_patches=self.num_patches)

                if len(regions) < self.num_patches * 0.7:
                    print(f"[DR] ERROR: Only {len(regions)} usable patches detected")

            print(f"[DR] Detection complete: {len(regions)} patches detected")
            return {
                'roi': None,
                'regions': regions,
                'metadata': {
                    'num_patches': self.num_patches,
                    'num_patches_found': len(regions),
                    'detection_method': 'sift_ransac' if len(regions) == self.num_patches else 'grid'
                }
            }

        # For non-36-patch charts, raise error (not supported without manual marking)
        raise ValueError(f"Automatic detection not supported for {self.num_patches}-patch charts. Use manual_marking=True.")

    def manual_mark_regions(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Manual ROI marking for Dynamic Range charts.

        User clicks on patch centers to mark ROIs.
        """
        # Implementation moved from main.py
        from .manual_marking import manual_mark_hdr_patches

        return manual_mark_hdr_patches(image, num_patches=self.num_patches)

    def calculate_kpis(self, image_path: str, regions: Any,
                      is_iq_analysis: bool = False) -> Dict[str, Any]:
        """
        Calculate Dynamic Range KPIs using composed calculators.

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
        patches = convert_boxes_to_patches(regions)

        if not patches:
            print("[DR] ERROR: No patches detected. Skipping KPI calculation.")
            return {
                KPIType.DYNAMIC_RANGE.value: {
                    'dynamic_range': 0,
                    'dynamic_range_db': 0,
                    'global_dr_db': 0,
                    'steps_used': 0,
                    'quality_based_dr': {},
                    'channel_analysis': {}
                }
            }

        # Iterate through composed calculators
        for kpi_type, calculator in self.calculators.items():
            try:
                result = calculator.calculate(
                    image=image,
                    patches=patches,
                    is_iq_analysis=is_iq_analysis
                )
                if isinstance(result, dict):
                    result['steps_used'] = len(patches)

                kpi_results[kpi_type.value] = result

            except Exception as e:
                print(f"[DR] Error calculating {kpi_type.value}: {e}")
                kpi_results[kpi_type.value] = None

        return kpi_results

    @staticmethod
    def compute_dr_base_score(dr_stops: float) -> float:
        if dr_stops < 4.0:
            return 10 * (dr_stops / 4.0)
        elif dr_stops < 6.5:
            return 50 + 20 * ((dr_stops - 4.0) / (6.5 - 4.0))
        elif dr_stops < 9.0:
            return 70 + 15 * ((dr_stops - 6.5) / (9.0 - 6.5))
        elif dr_stops < 11.0:
            return 85 + 10 * ((dr_stops - 9.0) / (11.0 - 9.0))
        else:
            return 95 + 5 * min((dr_stops - 11.0) / 3.0, 1.0)

    def _calculate_enhanced_score(self, dr_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate an enhanced composite score based on multiple DR metrics.

        Improved logic:
            • Band-normalized base score (SDR-aware)
            • Exposure penalties scaled for SDR vs HDR
            • Preserves original weighting philosophy
        """

        breakdown = {
            'base_score': 0,
            'high_quality_bonus': 0,
            'technical_quality': 0,
            'penalties': 0,
            'details': []
        }

        # ------------------------------------------------------------------
        # 1. Base Score (Max 60) — Band-Normalized
        # ------------------------------------------------------------------
        quality_dr = dr_result.get('quality_based_dr', {})
        med_dr = quality_dr.get('medium_6db', {}).get('stops', 0)

        # SDR-aware base scoring
        base_score = self.compute_dr_base_score(med_dr)

        base_score = max(0, min(60, base_score))
        breakdown['base_score'] = base_score
        breakdown['details'].append(
            f"Base Score (Med DR {med_dr:.2f} stops): +{base_score:.1f}"
        )

        # ------------------------------------------------------------------
        # 2. High Quality Bonus (Max 20)
        # ------------------------------------------------------------------
        high_dr = quality_dr.get('high_20db', {}).get('stops', 0)
        bonus_score = max(0, min(20, (high_dr - 4.0) * 5))
        breakdown['high_quality_bonus'] = bonus_score
        breakdown['details'].append(
            f"High Quality Bonus ({high_dr:.2f} stops): +{bonus_score:.1f}"
        )

        # ------------------------------------------------------------------
        # 3. Technical Quality (Max 20)
        # ------------------------------------------------------------------
        tech_score = 0

        # Gamma Consistency (10 pts)
        gamma = dr_result.get('gamma', 0)
        valid_gamma = (0.35 <= gamma <= 0.65) or (0.90 <= gamma <= 1.10)
        if valid_gamma:
            tech_score += 10
            breakdown['details'].append(f"Gamma Consistency ({gamma:.2f}): +10")
        else:
            breakdown['details'].append(
                f"Gamma Consistency ({gamma:.2f}): +0 (Non-standard)"
            )

        # Linearity (10 pts)
        r_sq = dr_result.get('gamma_r_squared', 0)
        if r_sq > 0.98:
            tech_score += 10
            breakdown['details'].append(f"Linearity (R² {r_sq:.3f}): +10")
        elif r_sq > 0.95:
            tech_score += 5
            breakdown['details'].append(f"Linearity (R² {r_sq:.3f}): +5")
        else:
            breakdown['details'].append(
                f"Linearity (R² {r_sq:.3f}): +0 (Poor fit)"
            )

        breakdown['technical_quality'] = tech_score

        # ------------------------------------------------------------------
        # 4. Penalties — SDR-aware exposure handling
        # ------------------------------------------------------------------
        penalty_score = 0
        exp_error = abs(dr_result.get('exposure_error_fstops', 0))

        if med_dr < 6.5:
            # SDR pipelines tolerate exposure drift better
            if exp_error > 2.5:
                penalty_score -= 10
                breakdown['details'].append(
                    f"Exposure Error ({exp_error:.2f} stops): -10 (SDR tolerant)"
                )
        else:
            # HDR pipelines require tighter control
            if exp_error > 2.0:
                penalty_score -= 20
                breakdown['details'].append(
                    f"Exposure Error ({exp_error:.2f} stops): -20"
                )
            elif exp_error > 1.0:
                penalty_score -= 10
                breakdown['details'].append(
                    f"Exposure Error ({exp_error:.2f} stops): -10"
                )

        breakdown['penalties'] = penalty_score

        # ------------------------------------------------------------------
        # Total Score
        # ------------------------------------------------------------------
        total_score = max(
            0,
            min(100, base_score + bonus_score + tech_score + penalty_score)
        )

        return {
            'score': round(total_score, 1),
            'breakdown': breakdown
        }
    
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
        dr_result = kpi_results.get('dynamic_range', {})

        # Extract scalar values
        dr_value = dr_result.get('dynamic_range', 0) if isinstance(dr_result, dict) else (dr_result if isinstance(dr_result, (int, float)) else 0)
        dr_db = dr_result.get('dynamic_range_db', 0) if isinstance(dr_result, dict) else 0
        global_dr_db = dr_result.get('global_dr_db', 0) if isinstance(dr_result, dict) else 0
        steps_used = dr_result.get('steps_used', 0) if isinstance(dr_result, dict) else 0

        # Calculate Enhanced Score
        score_data = self._calculate_enhanced_score(dr_result) if isinstance(dr_result, dict) else {'score': 0, 'breakdown': {}}
        score = score_data.get('score', 0)
        breakdown = score_data.get('breakdown', {})

        # --- Detailed Summary Generation (Imatest-Aligned) ---
        summary_lines.append("═══ DYNAMIC RANGE ANALYSIS SUMMARY ═══")
        summary_lines.append("")

        summary_lines.append("▸ DYNAMIC RANGE METRICS")
        summary_lines.append(f"  Stepwise DR: {dr_value:.2f} stops ({dr_db:.1f} dB)")
        summary_lines.append(f"  Global DR:   {global_dr_db / 6.0206:.2f} stops ({global_dr_db:.1f} dB)")
        summary_lines.append(f"  Steps Used:  {steps_used}")
        summary_lines.append("")

        if dr_value < 6.5:
            summary_lines.append("▸ NOTE: Limited dynamic range (likely non-HDR or SDR pipeline)")
            summary_lines.append("")

        # Quality-Based DR (Imatest style)
        quality_dr = dr_result.get('quality_based_dr', {}) if isinstance(dr_result, dict) else {}
        if quality_dr:
            summary_lines.append("▸ QUALITY-BASED DR (Imatest)")
            high_dr = quality_dr.get('high_20db', {})
            mh_dr = quality_dr.get('med_high_12db', {})
            med_dr = quality_dr.get('medium_6db', {})
            low_dr = quality_dr.get('low_0db', {})
            summary_lines.append(f"  High (≥20dB):     {high_dr.get('stops', 0):.2f} stops ({high_dr.get('db', 0):.1f} dB)")
            summary_lines.append(f"  Med-High (≥12dB): {mh_dr.get('stops', 0):.2f} stops ({mh_dr.get('db', 0):.1f} dB)")
            summary_lines.append(f"  Medium (≥6dB):    {med_dr.get('stops', 0):.2f} stops ({med_dr.get('db', 0):.1f} dB)")
            summary_lines.append(f"  Low (≥0dB):       {low_dr.get('stops', 0):.2f} stops ({low_dr.get('db', 0):.1f} dB)")
            summary_lines.append("")

        # SNR Stats
        channel_analysis = dr_result.get('channel_analysis', {}) if isinstance(dr_result, dict) else {}
        lum_analysis = channel_analysis.get('luminance', {})
        mean_snr = lum_analysis.get('mean_snr', 0.0)
        max_snr = lum_analysis.get('max_snr', 0.0)

        summary_lines.append("▸ SIGNAL QUALITY (SNR)")
        summary_lines.append(f"  Mean SNR: {mean_snr:.1f} dB")
        summary_lines.append(f"  Max SNR:  {max_snr:.1f} dB")
        summary_lines.append("")

        # Gamma (from OECF)
        gamma = dr_result.get('gamma', 0.0) if isinstance(dr_result, dict) else 0.0
        gamma_recip = dr_result.get('gamma_reciprocal', 0.0) if isinstance(dr_result, dict) else 0.0
        exp_error = dr_result.get('exposure_error_fstops', 0.0) if isinstance(dr_result, dict) else 0.0
        if gamma != 0:
            summary_lines.append("▸ OECF / GAMMA")
            summary_lines.append(f"  Gamma: {gamma:.3f} (1/γ = {gamma_recip:.2f})")
            summary_lines.append(f"  Exposure Error: {exp_error:+.2f} f-stops")
            summary_lines.append("")

        summary_lines.append(f"▸ OVERALL DR SCORE: {score:.1f} / 100")
        if 'details' in breakdown and breakdown['details']:
            for detail in breakdown['details']:
                summary_lines.append(f"  • {detail}")
        summary_lines.append("")

        # Interpretation guide
        summary_lines.append("▸ INTERPRETATION")
        summary_lines.append("  Score ≥90 (Excellent), ≥70 (Good), ≥50 (Acceptable)")

        if dr_value < 6.5:
            if score >= 60:
                status = "SDR RANGE (EXPECTED)"
            elif score >= 40:
                status = "LIMITED SDR"
            else:
                status = "POOR SDR"
        else:
            if score < 40:
                status = "FAIL"
            elif score < 70:
                status = "ACCEPTABLE"
            else:
                status = "PASS"

        # Prepare Chart Data
        chart_date = datetime.datetime.now().strftime("%d-%b-%Y %H:%M:%S")
        chart_data = {}

        # 0. Dynamic Range Summary Info Panel (always generated)
        # Shows key DR metrics in an Imatest-style info panel
        incident_lux = dr_result.get('incident_lux', 0) if isinstance(dr_result, dict) else 0
        exposure_time = dr_result.get('exposure_time', 0) if isinstance(dr_result, dict) else 0
        aperture = dr_result.get('aperture', 0) if isinstance(dr_result, dict) else 0

        # Get quality-based DR values for the info panel
        quality_dr = dr_result.get('quality_based_dr', {}) if isinstance(dr_result, dict) else {}
        high_dr = quality_dr.get('high_20db', {}).get('stops', 0)
        medium_dr = quality_dr.get('medium_6db', {}).get('stops', 0)
        low_dr = quality_dr.get('low_0db', {}).get('stops', dr_value)

        # Build info panel data
        info_panel_data = {
            'Dynamic Range': f'{dr_value:.1f} stops',
            'Dynamic Range (dB)': f'{dr_db:.1f} dB',
            'Mean SNR': f'{mean_snr:.1f} dB',
            'High Quality (≥20dB)': f'{high_dr:.1f} stops' if high_dr > 0 else 'N/A',
            'Medium Quality (≥6dB)': f'{medium_dr:.1f} stops' if medium_dr > 0 else 'N/A',
            'Low Quality (≥0dB)': f'{low_dr:.1f} stops' if low_dr > 0 else 'N/A'
        }

        custom_text_lines = [
            f"{chart_date}",
            f"DR: {dr_value:.1f} stops ({dr_db:.1f} dB)",
            f"SNR Mean: {mean_snr:.1f} dB"
        ]

        # Add ISO sensitivity if lux data is available
        if incident_lux > 0:
            if exposure_time > 0 and aperture > 0:
                iso_calculated = (incident_lux * (aperture ** 2)) / (exposure_time * 12.5)
            else:
                iso_calculated = dr_result.get('iso_sensitivity', 0) if isinstance(dr_result, dict) else 0

            info_panel_data['Incident Lux'] = f'{incident_lux:.1f} lux'
            info_panel_data['Calculated ISO'] = f'{iso_calculated:.0f}'

            summary_lines.insert(4, "▸ ISO SENSITIVITY (from Incident Lux)")
            summary_lines.insert(5, f"  Incident Lux: {incident_lux:.1f} lux")
            summary_lines.insert(6, f"  Calculated ISO: {iso_calculated:.0f}")
            summary_lines.insert(7, "")

        chart_data['iso_sensitivity'] = {
            'type': 'info_panel',
            'title': 'Dynamic Range Summary',
            'data': info_panel_data,
            'custom_text': custom_text_lines
        }

        # 1. Multi-Channel Tonal Response (Linear Scale)
        tonal_data = dr_result.get('tonal_response', {}) if isinstance(dr_result, dict) else {}
        if tonal_data and 'ideal_luminance' in tonal_data and 'measured_luminance' in tonal_data:
            datasets = [
                {
                    'label': 'Luminance (Y)',
                    'data': tonal_data['measured_luminance'],
                    'borderColor': '#95A5A6',
                    'backgroundColor': 'rgba(149, 165, 166, 0.1)',
                    'fill': False,
                    'tension': 0.1,
                    'pointRadius': 4
                },
                {
                    'label': 'Reference',
                    'data': tonal_data['ideal_luminance'],
                    'borderColor': '#2ECC71',
                    'borderDash': [5, 5],
                    'fill': False,
                    'tension': 0.1,
                    'pointRadius': 3
                }
            ]

            # Add R, G, B channels if available
            if 'measured_red' in tonal_data and tonal_data['measured_red']:
                datasets.insert(0, {
                    'label': 'Red',
                    'data': tonal_data['measured_red'],
                    'borderColor': '#FF6B6B',
                    'fill': False,
                    'tension': 0.1,
                    'pointRadius': 3
                })
            if 'measured_green' in tonal_data and tonal_data['measured_green']:
                datasets.insert(1, {
                    'label': 'Green',
                    'data': tonal_data['measured_green'],
                    'borderColor': '#4ECDC4',
                    'fill': False,
                    'tension': 0.1,
                    'pointRadius': 3
                })
            if 'measured_blue' in tonal_data and tonal_data['measured_blue']:
                datasets.insert(2, {
                    'label': 'Blue',
                    'data': tonal_data['measured_blue'],
                    'borderColor': '#45B7D1',
                    'fill': False,
                    'tension': 0.1,
                    'pointRadius': 3
                })

            chart_data['tonal_response'] = {
                'type': 'line',
                'labels': [str(i+1) for i in range(len(tonal_data['ideal_luminance']))],
                'datasets': datasets,
                'axis_labels': {
                    'x': 'Patch Index (Bright → Dark)',
                    'y': 'Luminance (Normalized 0-1)'
                },
                'summary_values': {
                    'Patches': str(len(tonal_data['measured_luminance']))
                }
            }

            # 2. Log-Log Tonal Response
            import math
            epsilon = 0.001
            ideal_lum = tonal_data['ideal_luminance']
            measured_lum = tonal_data['measured_luminance']

            log_ideal = [math.log10(max(v, epsilon)) for v in ideal_lum]
            log_measured = [math.log10(max(v, epsilon)) for v in measured_lum]

            chart_data['tonal_response_log'] = {
                'type': 'scatter',
                'labels': [],  # Scatter charts don't use labels, but template expects it
                'datasets': [
                    {
                        'label': 'Measured',
                        'data': [{'x': log_ideal[i], 'y': log_measured[i]} for i in range(len(log_ideal))],
                        'borderColor': '#E74C3C',
                        'backgroundColor': 'rgba(231, 76, 60, 0.6)',
                        'pointRadius': 5,
                        'showLine': True,
                        'tension': 0.1
                    },
                    {
                        'label': 'Ideal 1:1',
                        'data': [{'x': log_ideal[i], 'y': log_ideal[i]} for i in range(len(log_ideal))],
                        'borderColor': '#2ECC71',
                        'borderDash': [3, 3],
                        'pointRadius': 0,
                        'showLine': True
                    }
                ],
                'axis_labels': {
                    'x': 'Log₁₀ Reference Luminance',
                    'y': 'Log₁₀ Measured Luminance'
                },
                'summary_values': {
                    'Points': str(len(log_ideal))
                }
            }

            # 2b. Density Response with Polynomial Fits (Imatest-style)
            try:
                x_data = np.array(log_ideal)
                y_data = np.array(log_measured)

                # 1st order (linear) fit: y = a*x + b
                coeffs_1st = np.polyfit(x_data, y_data, 1)
                fit_1st = np.polyval(coeffs_1st, x_data)

                # 2nd order (quadratic) fit: y = a*x^2 + b*x + c
                coeffs_2nd = np.polyfit(x_data, y_data, 2)
                fit_2nd = np.polyval(coeffs_2nd, x_data)

                # 3rd order (cubic) fit for more complex responses
                coeffs_3rd = np.polyfit(x_data, y_data, 3)
                fit_3rd = np.polyval(coeffs_3rd, x_data)

                # Calculate R² for each fit
                ss_res_1 = np.sum((y_data - fit_1st) ** 2)
                ss_res_2 = np.sum((y_data - fit_2nd) ** 2)
                ss_res_3 = np.sum((y_data - fit_3rd) ** 2)
                ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)

                r2_1st = 1 - (ss_res_1 / ss_tot) if ss_tot > 0 else 0
                r2_2nd = 1 - (ss_res_2 / ss_tot) if ss_tot > 0 else 0
                r2_3rd = 1 - (ss_res_3 / ss_tot) if ss_tot > 0 else 0

                chart_data['density_polynomial_fits'] = {
                    'type': 'scatter',
                    'title': 'Density Response with Polynomial Fits',
                    'labels': [],
                    'datasets': [
                        {
                            'label': 'Measured Data',
                            'data': [{'x': log_ideal[i], 'y': log_measured[i]} for i in range(len(log_ideal))],
                            'borderColor': '#2c3e50',
                            'backgroundColor': 'rgba(44, 62, 80, 0.6)',
                            'pointRadius': 6,
                            'showLine': False
                        },
                        {
                            'label': f'1st Order (γ={coeffs_1st[0]:.2f}, R²={r2_1st:.3f})',
                            'data': [{'x': log_ideal[i], 'y': fit_1st[i]} for i in range(len(log_ideal))],
                            'borderColor': '#3498db',
                            'borderDash': [5, 5],
                            'pointRadius': 0,
                            'showLine': True,
                            'tension': 0.1
                        },
                        {
                            'label': f'2nd Order (R²={r2_2nd:.3f})',
                            'data': [{'x': log_ideal[i], 'y': fit_2nd[i]} for i in range(len(log_ideal))],
                            'borderColor': '#e74c3c',
                            'borderDash': [10, 5],
                            'pointRadius': 0,
                            'showLine': True,
                            'tension': 0.3
                        },
                        {
                            'label': f'3rd Order (R²={r2_3rd:.3f})',
                            'data': [{'x': log_ideal[i], 'y': fit_3rd[i]} for i in range(len(log_ideal))],
                            'borderColor': '#9b59b6',
                            'borderDash': [3, 3],
                            'pointRadius': 0,
                            'showLine': True,
                            'tension': 0.4
                        },
                        {
                            'label': 'Ideal 1:1',
                            'data': [{'x': log_ideal[i], 'y': log_ideal[i]} for i in range(len(log_ideal))],
                            'borderColor': '#2ecc71',
                            'borderDash': [2, 2],
                            'pointRadius': 0,
                            'showLine': True
                        }
                    ],
                    'axis_labels': {
                        'x': 'Log₁₀ Reference Luminance',
                        'y': 'Log₁₀ Measured Luminance'
                    },
                    'summary_values': {
                        'Gamma (1st)': f'{coeffs_1st[0]:.3f}',
                        'R² (1st)': f'{r2_1st:.4f}',
                        'R² (2nd)': f'{r2_2nd:.4f}',
                        'R² (3rd)': f'{r2_3rd:.4f}'
                    },
                    'custom_text': [
                        f"{chart_date}",
                        f"Gamma (1st order): {coeffs_1st[0]:.3f}",
                        f"Best Fit: {'3rd' if r2_3rd > r2_2nd and r2_3rd > r2_1st else ('2nd' if r2_2nd > r2_1st else '1st')} Order"
                    ]
                }
            except Exception:
                # Polynomial fit failed, skip this chart
                pass

        # 3. Multi-Channel SNR (Scene-Referenced vs Exposure)
        if isinstance(dr_result, dict) and 'per_patch_snr_Y' in dr_result:
            snr_Y = dr_result.get('per_patch_snr_Y', [])
            snr_R = dr_result.get('per_patch_snr_R', [])
            snr_G = dr_result.get('per_patch_snr_G', [])
            snr_B = dr_result.get('per_patch_snr_B', [])

            # Get exposure data for X-axis
            oecf_data = dr_result.get('oecf', {}) if isinstance(dr_result, dict) else {}
            exposure_db = oecf_data.get('exposure_db', [])
            if not exposure_db or len(exposure_db) != len(snr_Y):
                # Fallback to patch index if exposure data missing/mismatched
                exposure_db = [float(i) for i in range(len(snr_Y))]
                x_axis_label = 'Patch Index'
            else:
                x_axis_label = 'Exposure (dB)'

            snr_datasets = []

            # Helper to create scatter data points
            def create_scatter_data(y_values, x_values):
                 return [{'x': x_values[i], 'y': y_values[i]} for i in range(min(len(x_values), len(y_values)))]

            snr_datasets.append({
                'label': 'Luminance (Y)',
                'data': create_scatter_data(snr_Y, exposure_db),
                'borderColor': '#95A5A6',
                'backgroundColor': 'rgba(149, 165, 166, 0.2)',
                'showLine': True,
                'fill': False,
                'tension': 0.1,
                'pointRadius': 4
            })

            if snr_R and len(snr_R) == len(snr_Y):
                snr_datasets.append({
                    'label': 'Red',
                    'data': create_scatter_data(snr_R, exposure_db),
                    'borderColor': '#FF6B6B',
                    'showLine': True,
                    'fill': False,
                    'tension': 0.1,
                    'pointRadius': 3
                })
            if snr_G and len(snr_G) == len(snr_Y):
                snr_datasets.append({
                    'label': 'Green',
                    'data': create_scatter_data(snr_G, exposure_db),
                    'borderColor': '#4ECDC4',
                    'showLine': True,
                    'fill': False,
                    'tension': 0.1,
                    'pointRadius': 3
                })
            if snr_B and len(snr_B) == len(snr_Y):
                snr_datasets.append({
                    'label': 'Blue',
                    'data': create_scatter_data(snr_B, exposure_db),
                    'borderColor': '#45B7D1',
                    'showLine': True,
                    'fill': False,
                    'tension': 0.1,
                    'pointRadius': 3
                })

            # Add quality level threshold lines
            # For scatter plots, we need start/end points for horizontal lines
            min_x = min(exposure_db) if exposure_db else 0
            max_x = max(exposure_db) if exposure_db else 36

            quality_thresholds = [
                {'value': 20, 'label': 'High (≥20 dB)', 'color': '#27AE60'},
                {'value': 12, 'label': 'M-H (≥12 dB)', 'color': '#F39C12'},
                {'value': 6, 'label': 'Med (≥6 dB)', 'color': '#E67E22'},
                {'value': 0, 'label': 'Low (≥0 dB)', 'color': '#C0392B'}
            ]
            for threshold in quality_thresholds:
                snr_datasets.append({
                    'label': threshold['label'],
                    'data': [{'x': min_x, 'y': threshold['value']}, {'x': max_x, 'y': threshold['value']}],
                    'borderColor': threshold['color'],
                    'borderDash': [5, 5],
                    'borderWidth': 1.5,
                    'showLine': True,
                    'fill': False,
                    'pointRadius': 0,
                    'tension': 0
                })

            chart_data['snr'] = {
                'type': 'scatter',
                'labels': [], # Scatter doesn't use labels
                'datasets': snr_datasets,
                'axis_labels': {
                    'x': x_axis_label,
                    'y': 'SNR (dB)'
                },
                'summary_values': {
                    'Mean SNR': f'{mean_snr:.1f} dB',
                    'Max SNR': f'{max_snr:.1f} dB'
                }
            }

        # 4. Dynamic Range Bar Chart
        chart_data['dynamic_range'] = {
            'type': 'bar',
            'labels': ['Stepwise DR', 'Global DR'],
            'datasets': [{
                'label': 'Dynamic Range (Stops)',
                'data': [dr_value, global_dr_db / 6.0206],
                'backgroundColor': ['#3498db', '#9b59b6'],
                'borderColor': ['#2980b9', '#8e44ad'],
                'borderWidth': 1
            }],
            'axis_labels': {
                'x': 'Measurement Type',
                'y': 'Dynamic Range (Stops)'
            },
            'summary_values': {
                'Stepwise DR': f'{dr_value:.2f} stops',
                'Global DR': f'{global_dr_db / 6.0206:.2f} stops'
            }
        }

        # 5. Per-Channel DR & SNR Analysis (Grouped Bar Chart)
        if channel_analysis:
            channels = []
            dr_values_db = []
            mean_snr_values = []

            for ch_name in ['red', 'green', 'blue', 'luminance']:
                if ch_name in channel_analysis:
                    ch_data = channel_analysis[ch_name]
                    channels.append(ch_name.capitalize())
                    dr_values_db.append(ch_data.get('dynamic_range_db', 0))
                    mean_snr_values.append(ch_data.get('mean_snr', 0))

            if channels:
                chart_data['channel_analysis'] = {
                    'type': 'bar',
                    'labels': channels,
                    'datasets': [
                        {
                            'label': 'DR (dB)',
                            'data': dr_values_db,
                            'backgroundColor': 'rgba(52, 152, 219, 0.7)',
                            'borderColor': 'rgba(41, 128, 185, 1)',
                            'borderWidth': 1
                        },
                        {
                            'label': 'Mean SNR (dB)',
                            'data': mean_snr_values,
                            'backgroundColor': 'rgba(231, 76, 60, 0.7)',
                            'borderColor': 'rgba(192, 57, 43, 1)',
                            'borderWidth': 1
                        }
                    ],
                    'axis_labels': {
                        'x': 'Channel',
                        'y': 'Value (dB)'
                    },
                    'summary_values': {
                        'Channels': str(len(channels))
                    }
                }

        # 6. OECF Density Response Chart (Imatest style)
        oecf_data = dr_result.get('oecf', {}) if isinstance(dr_result, dict) else {}
        log_pixel = oecf_data.get('log_pixel_level', [])
        exposure_db = oecf_data.get('exposure_db', [])

        # Use patch indices if exposure_db not available
        if not exposure_db or len(exposure_db) != len(log_pixel):
            exposure_db = [float(i) for i in range(len(log_pixel))]
            x_axis_label = 'Patch Index'
        else:
            x_axis_label = 'Exposure (dB)'

        # Get per-channel data for OECF
        per_patch = dr_result.get('per_patch_data', {}) if isinstance(dr_result, dict) else {}
        measured_r = per_patch.get('measured_red', [])
        measured_g = per_patch.get('measured_green', [])
        measured_b = per_patch.get('measured_blue', [])

        # Stats for Custom Text Overlay
        gamma = dr_result.get('gamma', 0.0) if isinstance(dr_result, dict) else 0.0
        # Placeholder for image dimensions/date
        img_dims = "Dimensions: N/A"
        chart_date = datetime.datetime.now().strftime("%d-%b-%Y %H:%M:%S")

        custom_text_lines = [
            f"{chart_date}",
            f"Gamma = {gamma:.3f}",
            f"Dynamic Range: {dr_value:.2f} stops ({dr_db:.1f} dB)"
        ]

        import math
        def safe_log10(vals):
            return [math.log10(max(v, 1e-10)) for v in vals]

        def create_oecf_scatter(y_data, x_data):
                return [{'x': x_data[i], 'y': y_data[i]} for i in range(min(len(x_data), len(y_data)))]

        oecf_datasets = []

        # Add R, G, B channels
        if measured_r and len(measured_r) == len(log_pixel):
            oecf_datasets.append({
                'label': 'Red',
                'data': create_oecf_scatter(safe_log10(measured_r), exposure_db),
                'borderColor': '#FF6B6B',
                'showLine': True,
                'fill': False,
                'tension': 0.1,
                'pointRadius': 3
            })
        if measured_g and len(measured_g) == len(log_pixel):
            oecf_datasets.append({
                'label': 'Green',
                'data': create_oecf_scatter(safe_log10(measured_g), exposure_db),
                'borderColor': '#4ECDC4',
                'showLine': True,
                'fill': False,
                'tension': 0.1,
                'pointRadius': 3
            })
        if measured_b and len(measured_b) == len(log_pixel):
            oecf_datasets.append({
                'label': 'Blue',
                'data': create_oecf_scatter(safe_log10(measured_b), exposure_db),
                'borderColor': '#45B7D1',
                'showLine': True,
                'fill': False,
                'tension': 0.1,
                'pointRadius': 3
            })

        # Add Luminance (Y)
        oecf_datasets.append({
            'label': 'Luminance (Y)',
            'data': create_oecf_scatter(log_pixel, exposure_db),
            'borderColor': '#95A5A6',
            'backgroundColor': 'rgba(149, 165, 166, 0.2)',
            'showLine': True,
            'fill': False,
            'tension': 0.1,
            'pointRadius': 4
        })

        # OECF Chart Configuration
        chart_data['oecf_density'] = {
            'type': 'scatter',
            'labels': [],
            'datasets': oecf_datasets,
            'axis_labels': {
                'x': x_axis_label,
                'y': 'Log₁₀(Pixel Level)'
            },
            'custom_text': custom_text_lines,
            'annotations': {}
        }

        # 7. Quality-Based DR Bar Chart (Imatest style - 4 thresholds)
        quality_dr = dr_result.get('quality_based_dr', {}) if isinstance(dr_result, dict) else {}

        # Prepare annotations for SNR chart
        snr_annotations = {}
        if quality_dr:
            high_dr = quality_dr.get('high_20db', {})
            mh_dr = quality_dr.get('med_high_12db', {})
            med_dr = quality_dr.get('medium_6db', {})
            low_dr = quality_dr.get('low_0db', {})

            # 1. Quality Labels (Bar Chart)
            quality_labels = ['High (≥20dB)', 'Med-High (≥12dB)', 'Medium (≥6dB)', 'Low (≥0dB)']
            quality_stops = [
                high_dr.get('stops', 0),
                mh_dr.get('stops', 0),
                med_dr.get('stops', 0),
                low_dr.get('stops', 0)
            ]

            chart_data['quality_dr'] = {
                'type': 'bar',
                'labels': quality_labels,
                'datasets': [
                    {
                        'label': 'DR (Stops)',
                        'data': quality_stops,
                        'backgroundColor': ['#27AE60', '#F39C12', '#E67E22', '#C0392B'],
                        'borderColor': ['#1E8449', '#D68910', '#CA6F1E', '#A93226'],
                        'borderWidth': 1
                    }
                ],
                'axis_labels': {
                    'x': 'Quality Level (SNR Threshold)',
                    'y': 'Dynamic Range (Stops)'
                },
                'summary_values': {
                    'High': f'{high_dr.get("stops", 0):.2f}',
                    'Low': f'{low_dr.get("stops", 0):.2f}'
                }
            }

            # 2. Annotations for SNR Chart (Threshold Lines)
            # Thresholds: 20, 12, 6, 0 dB
            thresholds = [
                (20, 'High', '#27AE60', high_dr.get('stops', 0)),
                (12, 'M-H', '#F39C12', mh_dr.get('stops', 0)),
                (6, 'Med', '#E67E22', med_dr.get('stops', 0)),
                (0, 'Low-0dB', '#C0392B', low_dr.get('stops', 0))
            ]

            for i, (val, label, color, dr_val) in enumerate(thresholds):
                snr_annotations[f'line_{i}'] = {
                    'type': 'line',
                    'yMin': val,
                    'yMax': val,
                    'borderColor': color,
                    'borderWidth': 2,
                    'borderDash': [6, 6],
                    'label': {
                        'content': f'{label}: {dr_val:.1f}',
                        'display': True,
                        'position': 'end',
                        'backgroundColor': 'rgba(255,255,255,0.8)',
                        'color': color,
                        'font': {'weight': 'bold'}
                    }
                }

            # 3. Gray Box for Poor SNR (< 0 dB)
            snr_annotations['box_poor'] = {
                'type': 'box',
                'yMin': -100,
                'yMax': 0,
                'backgroundColor': 'rgba(0, 0, 0, 0.1)',
                'borderWidth': 0,
                'label': {
                    'content': 'Poor SNR (< 0dB)',
                    'display': True,
                    'position': 'center'
                }
            }

            # Update SNR chart with annotations and custom text
            if 'snr' in chart_data:
                chart_data['snr']['annotations'] = snr_annotations
                chart_data['snr']['custom_text'] = custom_text_lines

        # Restructure chart_data into standard_charts and chart_groups
        # Filter out None values and non-standard chart types
        def filter_charts(charts_dict):
            return {k: v for k, v in charts_dict.items()
                    if v is not None and isinstance(v, dict) and 'labels' in v and 'datasets' in v}

        chart_groups = [
            {
                'title': 'OECF / Density Response',
                'charts': filter_charts({
                    'oecf_density': chart_data.get('oecf_density'),
                    'tonal_response_log': chart_data.get('tonal_response_log')
                })
            },
            {
                'title': 'Tonal Response (Linear)',
                'charts': filter_charts({
                    'tonal_response': chart_data.get('tonal_response')
                })
            },
            {
                'title': 'Scene-Referenced SNR',
                'charts': filter_charts({
                    'snr': chart_data.get('snr')
                })
            },
            {
                'title': 'Dynamic Range Analysis',
                'charts': filter_charts({
                    'quality_dr': chart_data.get('quality_dr'),
                    'dynamic_range': chart_data.get('dynamic_range')
                })
            },
            {
                'title': 'Per-Channel Analysis',
                'charts': filter_charts({
                    'channel_analysis': chart_data.get('channel_analysis')
                })
            }
        ]
        # Remove empty chart groups
        chart_groups = [g for g in chart_groups if g['charts']]

        final_chart_data = {
            'standard_charts': {},
            'chart_groups': chart_groups,
            'iso_sensitivity': chart_data.get('iso_sensitivity')  # Special info panel visualization
        }

        return {
            'summary': "\n".join(summary_lines),
            'score': score,
            'details': {
                'dr_stops': dr_value,
                'dr_db': dr_db,
                'mean_snr': mean_snr
            },
            'status': status,
            'chart_data': final_chart_data
        }
