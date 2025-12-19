# chart_processors/texture_processor.py

from typing import Dict, List, Any, Optional
from pathlib import Path
import numpy as np
import cv2
import json
import datetime

from .base import ChartProcessor
from .detection_utils import BoundingBox, draw_detected_regions
from .circle_hough import detect_circles, classify_corners, validate_corners

from metrices import (
    KPIType,
    TextureMTFCalculator,
    TextureAcutanceCalculator,
    TextureBlurCalculator,
)

# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def _normalize(value: float, low: float, high: float) -> float:
    value = float(np.clip(value, low, high))
    return (value - low) / (high - low + 1e-6)

def _compute_psd_slope(gray: np.ndarray) -> float:
    gray = gray.astype(np.float32)

    h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    gray_win = gray * window

    f = np.fft.fft2(gray_win)
    fshift = np.fft.fftshift(f)
    psd = np.abs(fshift) ** 2

    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)

    tbin = np.bincount(r.ravel(), psd.ravel())
    nr = np.bincount(r.ravel())
    radial_psd = tbin / (nr + 1e-12)

    freqs = np.arange(len(radial_psd))

    f_min = 6
    f_max = min(len(freqs) // 2, len(freqs) - 1)
    valid = (freqs >= f_min) & (freqs <= f_max) & (radial_psd > 0)

    if np.count_nonzero(valid) < 10:
        return -2.0

    log_f = np.log(freqs[valid])
    log_psd = np.log(radial_psd[valid])

    slope, _ = np.polyfit(log_f, log_psd, 1)
    return float(np.clip(slope, -5.0, -0.5))

def _order_points_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)

# ---------------------------------------------------------------------
# Texture Chart Processor
# ---------------------------------------------------------------------
class TextureChartProcessor(ChartProcessor):
    """Processor for Texture / Spilled Coins / Dead Leaves charts."""

    def __init__(self, output_dir: Path, config: Optional[Dict[str, Any]] = None):
        super().__init__(output_dir, config)

        self.calculators = self._initialize_calculators()
        self.chart_mtf_exponent = self.config.get('chart_mtf_exponent', -1.0)
        self.gamma = self.config.get('gamma', 0.5)
        self.enable_manual_marking = self.config.get('enable_manual_marking', True)

    # 🔑 CRITICAL FIX — tells pipeline to call detect()
    def requires_detection(self) -> bool:
        return True

    def _initialize_calculators(self) -> Dict[KPIType, Any]:
        return {
            KPIType.TEXTURE_MTF: TextureMTFCalculator(
                chart_mtf_exponent=self.config.get('chart_mtf_exponent', -1.0)
            ),
            KPIType.TEXTURE_ACUTANCE: TextureAcutanceCalculator(),
            KPIType.TEXTURE_BLUR: TextureBlurCalculator(),
        }

    def get_chart_type(self) -> str:
        return "texture"

    def get_display_name(self) -> str:
        return "Texture / Spilled Coins / Dead Leaves"

    def get_description(self) -> str:
        return "Random pattern chart for texture sharpness analysis"

    def get_supported_kpis(self) -> List[KPIType]:
        return [
            KPIType.TEXTURE_MTF,
            KPIType.TEXTURE_ACUTANCE,
            KPIType.TEXTURE_BLUR,
        ]

    def supports_manual_marking(self) -> bool:
        return self.enable_manual_marking

    def identify(self, image: np.ndarray = None) -> Dict[str, Any]:
        return {
            'is_valid': True,
            'chart_type': 'texture',
            'confidence': 1.0
        }

    def detect_regions(self, image: np.ndarray, chart_path: str = None):
        result = self.detect(image)

        regions = result.get("regions", [])
        fiducials = result.get("fiducials", [])

        # Merge for visualization only
        all_regions = regions + fiducials

        num_regions = len(all_regions)
        confidence = 1.0

        result["regions"] = all_regions
        result["is_valid"] = True
        result["confidence"] = confidence
        result["num_regions"] = num_regions
        result["identification"] = {
            "chart_type": "texture",
            "confidence": confidence
        }

        return result
    
    def _fallback_center_roi(self, image: np.ndarray) -> BoundingBox:
        """
        Default center ROI fallback when fiducials / homography fail.
        """
        h, w = image.shape[:2]
        roi_fb = np.array(
            [
                [w * 0.26, h * 0.17],
                [w * 0.74, h * 0.17],
                [w * 0.74, h * 0.83],
                [w * 0.26, h * 0.83],
            ],
            dtype=np.float32,
        )
        return BoundingBox(label="Texture_ROI_Fallback", corners=roi_fb)

    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        debug = self.config.get("debug", False)

        project_root = Path(__file__).resolve().parents[1]
        ref_img_path = project_root / "reference_data" / "spilled_coins_chart.JPG"
        patch_json_path = project_root / "reference_data" / "chart_patches_spilled_coins.json"

        if not ref_img_path.exists():
            raise FileNotFoundError(f"Reference chart image not found: {ref_img_path}")
        if not patch_json_path.exists():
            raise FileNotFoundError(f"Texture ROI JSON not found: {patch_json_path}")

        with open(patch_json_path, "r") as f:
            data = json.load(f)

        ref_bgr = cv2.imread(str(ref_img_path))
        if ref_bgr is None:
            raise FileNotFoundError(f"Failed to read reference image: {ref_img_path}")

        h_ref, w_ref = ref_bgr.shape[:2]
        h_img, w_img = image.shape[:2]
        ORDER = ["TL", "TR", "BR", "BL"]
        fid_map = {}
        for f in data.get("fiducials", []):
            c = f["circle"]
            fid_map[f["label"]] = np.array([c["cx"] * w_ref, c["cy"] * h_ref], dtype=np.float32)

        if not all(k in fid_map for k in ORDER):
            raise ValueError("Reference JSON missing required fiducials (TL/TR/BR/BL)")

        ref_cx = np.mean([fid_map[k][0] for k in ORDER])
        ref_cy = np.mean([fid_map[k][1] for k in ORDER])

        ref_fids = []
        for k in ORDER:
            f = next(x for x in data["fiducials"] if x["label"] == k)
            cx = f["circle"]["cx"] * w_ref
            cy = f["circle"]["cy"] * h_ref
            r  = f["circle"]["r"]  * min(w_ref, h_ref)

            vx, vy = ref_cx - cx, ref_cy - cy
            norm = np.hypot(vx, vy) + 1e-6
            ref_fids.append([cx + vx * (r / norm), cy + vy * (r / norm)])

        ref_fids = _order_points_tl_tr_br_bl(np.array(ref_fids, np.float32))
        circles = detect_circles(image, debug=debug)
        corners = classify_corners(circles, image.shape)

        if not validate_corners(corners):
            return {
                "roi": None,
                "regions": [self._fallback_center_roi(image)],
                "metadata": {"detection_method": "fallback_fiducials"}
            }

        img_fids = []
        chart_cx = np.mean([corners[k].x for k in ORDER])
        chart_cy = np.mean([corners[k].y for k in ORDER])

        for k in ORDER:
            c = corners[k]
            vx, vy = chart_cx - c.x, chart_cy - c.y
            norm = np.hypot(vx, vy) + 1e-6
            img_fids.append([c.x + vx * (c.r / norm), c.y + vy * (c.r / norm)])

        img_fids = _order_points_tl_tr_br_bl(np.array(img_fids, np.float32))
        H_fid, _ = cv2.findHomography(ref_fids, img_fids, cv2.RANSAC, 3.0)
        if H_fid is None:
            return {
                "roi": None,
                "regions": [self._fallback_center_roi(image)],
                "metadata": {"detection_method": "fallback_fiducial_homography"}
            }

        region_def = data["regions"][0]
        roi_ref = np.array([[p["x"] * w_ref, p["y"] * h_ref] for p in region_def["polygon"]], dtype=np.float32)
        roi_img_fid = cv2.perspectiveTransform(roi_ref.reshape(-1, 1, 2), H_fid).reshape(-1, 2)

        # FIX #2: order corners for stability
        if roi_img_fid.shape[0] == 4:
            roi_img_fid = _order_points_tl_tr_br_bl(roi_img_fid)

        roi_img_fid[:, 0] = np.clip(roi_img_fid[:, 0], 0, w_img - 1)
        roi_img_fid[:, 1] = np.clip(roi_img_fid[:, 1], 0, h_img - 1)

        x, y, ww, hh = cv2.boundingRect(roi_img_fid.astype(np.int32))
        margin = int(0.25 * max(ww, hh))  # tune 0.15–0.30
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(w_img, x + ww + margin)
        y2 = min(h_img, y + hh + margin)

        img_crop = image[y1:y2, x1:x2]

        # Warp reference to image with fiducials, then take same crop
        ref_warped = cv2.warpPerspective(ref_bgr, H_fid, (w_img, h_img))
        ref_crop = ref_warped[y1:y2, x1:x2]

        H_delta = None
        ok_delta = False

        if img_crop.shape[0] < 64 or img_crop.shape[1] < 64:
            if debug:
                print("[TEXTURE] SIFT skipped: crop too small")
            H_delta = None
        else:
            sift = cv2.SIFT_create()
            g_ref = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY)
            g_img = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
            kp_r, des_r = sift.detectAndCompute(g_ref, None)
            kp_i, des_i = sift.detectAndCompute(g_img, None)
            ok_delta = False

            if des_r is not None and des_i is not None and len(kp_r) > 30 and len(kp_i) > 30:
                flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=80))
                matches = flann.knnMatch(des_r, des_i, k=2)
                good = []
                for mn in matches:
                    if len(mn) == 2:
                        m, n = mn
                        if m.distance < 0.70 * n.distance:
                            good.append(m)

                if len(good) >= 20:
                    src = np.float32([kp_r[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst = np.float32([kp_i[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    H_delta, mask = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
                    if H_delta is not None and mask is not None:
                        inliers = int(mask.sum())
                        inlier_ratio = inliers / max(1, len(good))

                        # ΔH should be small → check drift
                        crop_h, crop_w = g_img.shape[:2]
                        src_pts = src.reshape(-1, 2)
                        std_xy = np.std(src_pts, axis=0)

                        if std_xy.min() < 0.10 * min(crop_w, crop_h):
                            ok_delta = False

                        test = np.float32([[0,0],[crop_w,0],[crop_w,crop_h],[0,crop_h]]).reshape(-1,1,2)
                        warped = cv2.perspectiveTransform(test, H_delta).reshape(-1,2)
                        test = test.reshape(-1,2)
                        mean_disp = float(np.mean(np.linalg.norm(warped - test, axis=1)))
                        diag = float(np.hypot(crop_w, crop_h) + 1e-6)

                        # 🔒 SCALE REJECTION (CRITICAL)
                        sx = np.linalg.norm(H_delta[0:2, 0])
                        sy = np.linalg.norm(H_delta[0:2, 1])

                        scale_ok = (0.97 <= min(sx, sy)) and (max(sx, sy) <= 1.03)

                        if (
                            inliers >= 20 and
                            inlier_ratio >= 0.35 and
                            mean_disp <= 0.06 * diag and
                            scale_ok
                        ):
                            ok_delta = True
                        else:
                            ok_delta = False

                        if debug:
                            print(
                                f"[TEXTURE][SIFT] "
                                f"inliers={inliers} ratio={inlier_ratio:.2f} "
                                f"disp={mean_disp:.2f}px "
                                f"sx={sx:.3f} sy={sy:.3f} "
                                f"ok={ok_delta}"
                            )

        if ok_delta:
            T = np.array([[1, 0, x1], [0, 1, y1], [0, 0, 1]], np.float32)
            Tinv = np.array([[1, 0, -x1], [0, 1, -y1], [0, 0, 1]], np.float32)
            H_final = T @ H_delta @ Tinv @ H_fid
            method = "fiducial + constrained_sift"
        else:
            H_final = H_fid
            method = "fiducial_only (sift_rejected)"

        roi_img = cv2.perspectiveTransform(roi_ref.reshape(-1, 1, 2), H_final).reshape(-1, 2)

        if roi_img.shape[0] == 4:
            roi_img = _order_points_tl_tr_br_bl(roi_img)

        roi_img[:, 0] = np.clip(roi_img[:, 0], 0, w_img - 1)
        roi_img[:, 1] = np.clip(roi_img[:, 1], 0, h_img - 1)

        # Safety: clamp SIFT ROI inside fiducial ROI envelope
        fid_x, fid_y, fid_w, fid_h = cv2.boundingRect(roi_img_fid.astype(np.int32))
        roi_x, roi_y, roi_w, roi_h = cv2.boundingRect(roi_img.astype(np.int32))

        # ---- SIZE DRIFT CHECK ----
        if roi_w > 1.2 * fid_w or roi_h > 1.2 * fid_h:
            if debug:
                print("[TEXTURE] Rejecting SIFT ROI: size drift")
            roi_img = roi_img_fid.copy()
            H_final = H_fid         
            method = "fiducial_only"

            # 🔧 FIX: recompute ROI bounds
            roi_x, roi_y, roi_w, roi_h = cv2.boundingRect(
                roi_img.astype(np.int32)
            )

        # ---- CENTROID DRIFT CHECK ----
        fid_cx = fid_x + fid_w * 0.5
        fid_cy = fid_y + fid_h * 0.5
        roi_cx = roi_x + roi_w * 0.5
        roi_cy = roi_y + roi_h * 0.5

        center_dist = np.hypot(roi_cx - fid_cx, roi_cy - fid_cy)
        max_allowed_shift = 0.15 * max(fid_w, fid_h)

        if method != "fiducial_only" and center_dist > max_allowed_shift:
            if debug:
                print("[TEXTURE] Rejecting SIFT ROI: center drift")
            roi_img = roi_img_fid.copy()
            H_final = H_fid
            method = "fiducial_only"

        # FIX #1: BoundingBox must be created with keywords
        texture_region = BoundingBox(label="texture_roi", corners=roi_img)

        fid_boxes = []
        for k in ORDER:
            c = corners[k]
            rr = int(c.r) + 2
            fid_boxes.append(
                BoundingBox(
                    label=k,
                    corners=np.array([
                        [c.x-rr, c.y-rr],
                        [c.x+rr, c.y-rr],
                        [c.x+rr, c.y+rr],
                        [c.x-rr, c.y+rr]
                    ], np.float32),
                    confidence=c.confidence
                )
            )

        if debug:
            vis = draw_detected_regions(image, [texture_region] + fid_boxes)
            cv2.imwrite(str(self.output_dir / "debug_texture_final.png"), vis)

        return {
            "roi": None,
            "regions": [texture_region],
            "fiducials": fid_boxes,
            "metadata": {
                "detection_method": method,
                "fiducials_detected": 4,
                "confidence": 0.95
            }
        }

    def manual_mark_regions(self, image: np.ndarray) -> Dict[str, Any]:
        from .manual_marking import manual_mark_texture_region
        return manual_mark_texture_region(image)

    def calculate_kpis(self, image_path: str, regions: Any,
                       is_iq_analysis: bool = False) -> Dict[str, Any]:

        kpi_results = {}
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if regions:
            regions = [
                r for r in regions
                if isinstance(r, BoundingBox)
                and "texture" in r.label.lower()
            ]

        if not regions:
            raise ValueError("No texture ROI available for KPI calculation")

        mtf_data = None
        if KPIType.TEXTURE_MTF in self.calculators:
            mtf_data = self.calculators[KPIType.TEXTURE_MTF].calculate(
                image=image,
                patches=regions,
                is_iq_analysis=True,
                gamma=self.gamma
            )
            kpi_results[KPIType.TEXTURE_MTF.value] = mtf_data

        if KPIType.TEXTURE_ACUTANCE in self.calculators:
            kpi_results[KPIType.TEXTURE_ACUTANCE.value] = \
                self.calculators[KPIType.TEXTURE_ACUTANCE].calculate(
                    image=image,
                    patches=regions,
                    is_iq_analysis=is_iq_analysis,
                    mtf_data=mtf_data
                )

        if KPIType.TEXTURE_BLUR in self.calculators:
            kpi_results[KPIType.TEXTURE_BLUR.value] = \
                self.calculators[KPIType.TEXTURE_BLUR].calculate(
                    image=image,
                    patches=regions,
                    is_iq_analysis=is_iq_analysis,
                    acutance_data=kpi_results.get(KPIType.TEXTURE_ACUTANCE.value)
                )

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if regions:
            box = next((r for r in regions if 'texture' in r.label.lower()), regions[0])

            if getattr(box, "corners", None) is not None and len(box.corners) == 4:
                # polygon crop (true ROI)
                poly = box.corners.astype(np.int32)

                mask = np.zeros_like(gray, dtype=np.uint8)
                cv2.fillPoly(mask, [poly], 255)

                # apply mask
                masked = cv2.bitwise_and(gray, gray, mask=mask)

                # crop tight bounding rect
                x, y, w2, h2 = cv2.boundingRect(poly)
                gray = masked[y:y+h2, x:x+w2]
            else:
                # fallback rect crop
                gray = gray[box.y1:box.y2, box.x1:box.x2]


        kpi_results['texture_psd_slope'] = (
            _compute_psd_slope(gray)
            if gray.shape[0] >= 64 and gray.shape[1] >= 64
            else -2.0
        )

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

        chart_date = datetime.datetime.now().strftime("%d-%b-%Y %H:%M:%S")

        # Extract results
        mtf_data = kpi_results.get('texture_mtf', {}) or {}
        acutance_data = kpi_results.get('texture_acutance', {}) or {}
        blur_data = kpi_results.get('texture_blur', {}) or {}

        # Calculate overall score (simplified)
        # score = 100.0

        # --- Detailed Summary Generation (Ported from viz_texture.py) ---
        summary_lines.append("═══ TEXTURE ANALYSIS SUMMARY ═══")
        summary_lines.append("")

        # MTF Metrics
        mtf50 = mtf_data.get('mtf50', 0)
        mtf20 = mtf_data.get('mtf20', 0)
        mtf10 = mtf_data.get('mtf10', 0)

        summary_lines.append("▸ MTF METRICS (Spatial Frequency Response)")
        summary_lines.append(f"  MTF50: {mtf50:.4f} cycles/pixel")
        summary_lines.append(f"  MTF20: {mtf20:.4f} cycles/pixel")
        summary_lines.append(f"  MTF10: {mtf10:.4f} cycles/pixel")
        summary_lines.append("")

        # Perceptual Metrics
        acutance = acutance_data.get('acutance', 0)
        sqf = acutance_data.get('sqf', 0)

        summary_lines.append("▸ PERCEPTUAL QUALITY METRICS")
        summary_lines.append(f"  Texture Acutance (CPIQ): {acutance:.4f}")

        # Acutance Quality (CPIQ – texture charts)
        if acutance >= 0.20:
            acutance_quality = "Excellent"
        elif acutance >= 0.12:
            acutance_quality = "Good"
        elif acutance >= 0.05:
            acutance_quality = "Fair"
        else:
            acutance_quality = "Poor"

        summary_lines.append(f"    → Quality: {acutance_quality}")
        summary_lines.append(f"  Subjective Quality Factor (SQF, normalized): {sqf:.2f}")

        # SQF Grade
        # SQF Grade (SQF ∈ [0,1])
        if sqf >= 0.94: sqf_grade = "A+ (Excellent)"
        elif sqf >= 0.89: sqf_grade = "A (Very Good)"
        elif sqf >= 0.84: sqf_grade = "B+ (Good)"
        elif sqf >= 0.79: sqf_grade = "B (Above Average)"
        elif sqf >= 0.69: sqf_grade = "C+ (Average)"
        elif sqf >= 0.59: sqf_grade = "C (Below Average)"
        elif sqf >= 0.49: sqf_grade = "D (Poor)"
        else: sqf_grade = "F (Very Poor)"
        summary_lines.append(f"    → Grade: {sqf_grade}")

        psd_slope = kpi_results.get('texture_psd_slope', None)
        if psd_slope is None:
            psd_slope = -2.0  # fallback

        # Oversharpening
        oversharpen_warning = False
        if sqf > 1.05 and (psd_slope + 2.0) > 0.6:
            summary_lines.append("    → ⚠ WARNING: Possible oversharpening detected")
            status = "WARNING"
            oversharpen_warning = True

        summary_lines.append("")

        blur_val = blur_data.get('blur', 0)
        summary_lines.append(f"▸ TEXTURE BLUR: {blur_val:.4f}")
        summary_lines.append("")

        # Reference-chart tuned normalization
        acut_score = _normalize(acutance, 0.05, 0.20)
        mtf_score  = _normalize(mtf50, 0.0005, 0.010)
        blur_score = 1.0 - _normalize(blur_val, 20.0, 180.0)
        psd_score = 1.0 - _normalize(abs(psd_slope + 2.0), 0.0, 1.6)

        score = (
            0.25 * acut_score +
            0.20 * mtf_score +
            0.35 * psd_score +
            0.20 * blur_score
        ) * 100.0

        if oversharpen_warning:
            score = max(score - 10, 0)

        summary_lines.append("▸ OVERALL TEXTURE SCORE")
        summary_lines.append(f"  Score: {score:.1f} / 100")
        summary_lines.append(f"  PSD Slope: {psd_slope:.2f} (ideal ≈ -2)")
        if psd_slope < -2.8:
            summary_lines.append("▸ Texture Character: Over-smoothed (excessive denoising)")
        elif psd_slope > -1.2:
            summary_lines.append("▸ Texture Character: Over-sharpened (artificial detail boost)")
        else:
            summary_lines.append("▸ Texture Character: Natural texture statistics (no ISP distortion)")
        summary_lines.append("")

        # FIXED: texture should not be hard FAIL like functional charts
        if score >= 75:
            status = "PASS" if status != "WARNING" else status
        elif score >= 50:
            status = "ACCEPTABLE" if status == "PASS" else status
        else:
            status = "LOW TEXTURE DETAIL (Natural Scene)" if status == "PASS" else status

        # Prepare Chart Data
        chart_data = {
            'mtf_curve': None,
            'metrics': None
        }

        # 1. MTF Curve
        if isinstance(mtf_data, dict) and 'mtf_curve' in mtf_data:
            mtf_curve = mtf_data['mtf_curve']
            if 'frequencies' in mtf_curve and 'mtf_values' in mtf_curve:
                # Annotations for MTF Curve
                mtf_curve_annotations = {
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

                texture_custom_text = [
                    f"{chart_date}",
                    f"Acutance: {acutance:.4f} (Grade: {sqf_grade})",
                    f"SQF: {sqf:.2f}",
                    f"Message: {status}"
                ]

                chart_data['mtf_curve'] = {
                    'type': 'line',
                    'labels': [f"{f:.4f}" for f in mtf_curve['frequencies']],
                    'datasets': [{
                        'label': 'MTF Response',
                        'data': mtf_curve['mtf_values'],
                        'borderColor': '#3498db',
                        'backgroundColor': 'rgba(52, 152, 219, 0.2)',
                        'tension': 0.1,
                        'fill': True
                    }],
                    'axis_labels': {
                        'x': 'Frequency (cycles/pixel)',
                        'y': 'MTF'
                    },
                    'summary_values': {
                        'MTF50': f'{mtf50:.4f}',
                        'MTF20': f'{mtf20:.4f}'
                    },
                    'annotations': mtf_curve_annotations,
                    'custom_text': texture_custom_text
                }

        # 2. Metrics Bar Chart
        metrics_custom_text = [
            f"{chart_date}",
            f"Acutance: {acutance:.4f}",
            f"SQF: {sqf:.2f}",
            f"Blur: {blur_val:.4f}"
        ]

        chart_data['metrics'] = {
            'type': 'bar',
            'labels': ['MTF50', 'MTF20', 'MTF10', 'Acutance'],
            'datasets': [{
                'label': 'Value',
                'data': [mtf50, mtf20, mtf10, acutance],
                'backgroundColor': [
                    'rgba(52, 152, 219, 0.6)',
                    'rgba(46, 204, 113, 0.6)',
                    'rgba(241, 196, 15, 0.6)',
                    'rgba(155, 89, 182, 0.6)'
                ],
                'borderColor': [
                    'rgba(52, 152, 219, 1)',
                    'rgba(46, 204, 113, 1)',
                    'rgba(241, 196, 15, 1)',
                    'rgba(155, 89, 182, 1)'
                ],
                'borderWidth': 1
            }],
            'axis_labels': {
                'x': 'Metric',
                'y': 'Value'
            },
            'summary_values': {
                'Acutance': f'{acutance:.4f}',
                'SQF': f'{sqf:.2f}',
                'Blur': f'{blur_val:.4f}'
            },
            'custom_text': metrics_custom_text
        }

        # 3. Texture Frequency Analysis
        texture_freq_data = mtf_data.get('frequency_analysis', {})
        if texture_freq_data:
            freq_bands = texture_freq_data.get('frequency_bands', [])
            texture_response = texture_freq_data.get('texture_response', [])
            noise_response = texture_freq_data.get('noise_response', [])
            snr_texture = texture_freq_data.get('texture_snr', [])

            if freq_bands and texture_response:
                freq_datasets = [
                    {
                        'label': 'Texture Response',
                        'data': texture_response,
                        'borderColor': '#3498db',
                        'backgroundColor': 'rgba(52, 152, 219, 0.2)',
                        'tension': 0.3,
                        'fill': True
                    }
                ]

                if noise_response:
                    freq_datasets.append({
                        'label': 'Noise Floor',
                        'data': noise_response,
                        'borderColor': '#e74c3c',
                        'borderDash': [5, 5],
                        'tension': 0.3,
                        'fill': False
                    })

                if snr_texture:
                    freq_datasets.append({
                        'label': 'Texture SNR',
                        'data': snr_texture,
                        'borderColor': '#2ecc71',
                        'yAxisID': 'y2',
                        'tension': 0.3,
                        'fill': False
                    })

                chart_data['texture_frequency'] = {
                    'type': 'line',
                    'title': 'Texture Frequency Analysis (Dead Leaves)',
                    'labels': [f"{f:.3f}" for f in freq_bands],
                    'datasets': freq_datasets,
                    'axis_labels': {
                        'x': 'Spatial Frequency (cycles/pixel)',
                        'y': 'Response Level',
                        'y2': 'SNR (dB)'
                    },
                    'summary_values': {
                        'Peak Freq': f'{freq_bands[texture_response.index(max(texture_response))]:.3f}' if texture_response else 'N/A',
                        'Max Response': f'{max(texture_response):.3f}' if texture_response else 'N/A'
                    },
                    'custom_text': [
                        f"{chart_date}",
                        "Dead Leaves/Spilled Coins Texture Analysis",
                        f"Acutance: {acutance:.4f}"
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

        # 4. Oversharpening Visualization
        oversharpening_data = mtf_data.get('oversharpening_analysis', {})
        if oversharpening_data or sqf > 1.05:
            overshoot = oversharpening_data.get('overshoot', max(0, sqf - 1.0))
            ringing = oversharpening_data.get('ringing', 0)
            edge_enhancement = oversharpening_data.get('edge_enhancement', 0)

            if sqf > 1.10:
                severity = 'Severe'
                severity_color = '#e74c3c'
            elif sqf > 1.05:
                severity = 'Moderate'
                severity_color = '#f39c12'
            elif sqf > 1.00:
                severity = 'Mild'
                severity_color = '#f1c40f'
            else:
                severity = 'None'
                severity_color = '#2ecc71'

            chart_data['oversharpening'] = {
                'type': 'bar',
                'title': 'Oversharpening Analysis',
                'labels': ['SQF Overshoot', 'Ringing', 'Edge Enhancement'],
                'datasets': [{
                    'label': 'Oversharpening Indicators',
                    'data': [overshoot, ringing, edge_enhancement],
                    'backgroundColor': [
                        severity_color if overshoot > 0 else 'rgba(46, 204, 113, 0.6)',
                        'rgba(241, 196, 15, 0.6)' if ringing > 0 else 'rgba(46, 204, 113, 0.6)',
                        'rgba(155, 89, 182, 0.6)' if edge_enhancement > 0 else 'rgba(46, 204, 113, 0.6)'
                    ],
                    'borderWidth': 1
                }],
                'axis_labels': {
                    'x': 'Indicator',
                    'y': 'Value'
                },
                'summary_values': {
                    'SQF': f'{sqf:.2f}',
                    'Severity': severity,
                    'Overshoot': f'{overshoot:.1f}'
                },
                'custom_text': [
                    f"{chart_date}",
                    f"SQF: {sqf:.2f} (Oversharpening: {severity})",
                    "SQF > 1.05 indicates oversharpening"
                ],
                'annotations': {
                    'line_threshold': {
                        'type': 'line',
                        'yMin': 5,
                        'yMax': 5,
                        'borderColor': 'rgba(241, 196, 15, 0.7)',
                        'borderWidth': 2,
                        'borderDash': [5, 5],
                        'label': {
                            'content': 'Warning Threshold',
                            'display': True,
                            'position': 'end'
                        }
                    }
                }
            }

        grouped_chart_keys = ['mtf_curve', 'metrics', 'texture_frequency', 'oversharpening']

        def filter_charts(charts_dict):
            return {k: v for k, v in charts_dict.items()
                    if v is not None and isinstance(v, dict) and 'labels' in v and 'datasets' in v}

        standard_charts = {}
        for key, val in chart_data.items():
            if key not in grouped_chart_keys:
                if val is not None and isinstance(val, dict) and 'labels' in val and 'datasets' in val:
                    standard_charts[key] = val

        filtered_charts = filter_charts({
            'mtf_curve': chart_data.get('mtf_curve'),
            'metrics': chart_data.get('metrics'),
            'texture_frequency': chart_data.get('texture_frequency'),
            'oversharpening': chart_data.get('oversharpening')
        })

        chart_groups = []
        if filtered_charts:
            chart_groups.append({
                'title': 'Texture Analysis',
                'charts': filtered_charts
            })

        final_chart_data = {
            'standard_charts': standard_charts,
            'chart_groups': chart_groups
        }

        return {
            'summary': "\n".join(summary_lines),
            'score': score,
            'details': {
                'acutance': acutance,
                'sqf': sqf,
                'mtf50': mtf50,
                'blur': blur_val,
                'psd_slope': psd_slope
            },
            'status': status,
            'chart_data': final_chart_data
        }