"""Autofocus Consistency Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, List, Union
import os

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class AutofocusConsistencyCalculator(MetricCalculator):
    """
    Calculator for Autofocus (AF) Consistency metrics.

    Measures:
    - MTF50 per capture (estimated from edge profiles)
    - Coefficient of Variation (CV)
    - AF Success Rate

    **Important Note on MTF50 Estimation**:
    This calculator uses a gradient-based MTF50 estimation method for
    computational efficiency. This provides accurate **relative measurements**
    for consistency analysis (comparing focus quality across multiple captures)
    but does NOT provide absolute MTF50 values.

    For absolute MTF50 measurements, use the MTFCalculator with slanted edge
    analysis per ISO 12233.

    The gradient-based approach is suitable for:
    - Autofocus repeatability testing
    - Focus consistency analysis
    - Relative sharpness comparison

    It is NOT suitable for:
    - Absolute MTF50 measurements
    - Lens performance characterization
    - Compliance with ISO 12233 specifications
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.AUTOFOCUS_CONSISTENCY}

    def get_metric_type(self) -> KPIType:
        return KPIType.AUTOFOCUS_CONSISTENCY

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "AF Repeatability and Focus Variation (MTF50-based)"

    def is_chart_agnostic(self) -> bool:
        return True  # Any high contrast target with edges

    def requires_reference_data(self) -> bool:
        return False

    def _estimate_mtf50(self, image: np.ndarray) -> float:
        """
        Estimate MTF50 using gradient-based edge analysis.

        This is a computational approximation suitable for relative sharpness
        comparison across multiple captures. It uses gradient magnitude as a
        proxy for MTF50.

        **Note**: This is NOT a true MTF50 measurement per ISO 12233.
        For absolute MTF50 values, use MTFCalculator with slanted edge analysis.

        Args:
            image: Grayscale image

        Returns:
            float: Gradient-based sharpness score (relative MTF50 proxy)
        """
        # Compute gradient magnitude
        gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)

        # Find strong edges
        threshold = np.percentile(mag, 95)
        edges = mag > threshold

        if np.sum(edges) == 0:
            return 0.0

        # Extract edge profiles (simplified: just use gradient width)
        # A sharper edge has a narrower gradient profile (higher max gradient relative to area)
        # We can use the average gradient magnitude of the top 5% pixels as a sharpness score
        # This correlates linearly with MTF50 for the same content

        # For true MTF50, we need slanted edge analysis which is complex here.
        # We will use a robust proxy: Mean magnitude of strong edges.
        # This is proportional to contrast/rise_distance.

        score = np.mean(mag[edges])
        return float(score)

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.AUTOFOCUS_CONSISTENCY,
                  **kwargs) -> Any:
        """
        Calculate AF consistency from multiple captures of the same scene.

        Args:
            image: List of capture images
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            frames = []
            if isinstance(image, list):
                frames = image
            elif isinstance(image, np.ndarray):
                frames = [image]

            # Ensure grayscale
            processed_frames = []
            for f in frames:
                if len(f.shape) == 3:
                    # Chart processors pass RGB images (already converted from BGR)
                    processed_frames.append(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY))
                else:
                    processed_frames.append(f)
            frames = processed_frames

            if not frames:
                print("Warning: Need multiple frames for AF consistency.", file=sys.stderr)
                if is_iq_analysis:
                    return {'af_consistency_cv': 0.0}
                return 0.0

            # Calculate MTF50 (or proxy) for each frame
            mtf_scores = []
            for frame in frames:
                # Use center crop for AF analysis
                h, w = frame.shape
                center = frame[h//4:3*h//4, w//4:3*w//4]
                score = self._estimate_mtf50(center)
                mtf_scores.append(score)

            mtf_scores = np.array(mtf_scores)
            mean_mtf = np.mean(mtf_scores)
            std_mtf = np.std(mtf_scores, ddof=1) if len(mtf_scores) > 1 else 0.0

            # Coefficient of Variation (CV)
            cv = (std_mtf / mean_mtf) * 100.0 if mean_mtf > 0 else 0.0

            # Success rate: Fraction of shots within 5% of max sharpness
            max_mtf = np.max(mtf_scores) if len(mtf_scores) > 0 else 0
            if max_mtf > 0:
                success_threshold = 0.95 * max_mtf
                success_count = np.sum(mtf_scores >= success_threshold)
                success_rate = (success_count / len(mtf_scores)) * 100.0
            else:
                success_rate = 0.0

            if not is_iq_analysis:
                return float(cv)
            else:
                return {
                    'af_consistency_cv': float(cv),
                    'af_success_rate_percent': float(success_rate),
                    'mean_mtf_score': float(mean_mtf),
                    'std_mtf_score': float(std_mtf),
                    'mtf_scores': mtf_scores.tolist(),
                    'num_captures': len(frames)
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'af_consistency_cv': 0.0}
            return 0.0
