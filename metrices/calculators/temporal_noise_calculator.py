"""Temporal Noise Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, List, Union
import os

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class TemporalNoiseCalculator(MetricCalculator):
    """
    Calculator for Temporal Noise metrics.

    Measures noise across multiple frames to separate temporal from spatial noise.
    """

    def __init__(self, **config):
        """
        Initialize Temporal Noise calculator.

        Args:
            **config: Additional configuration
        """
        super().__init__(**config)
        self.supported_metrics: Set[KPIType] = {KPIType.TEMPORAL_NOISE}

    def get_metric_type(self) -> KPIType:
        """Return primary metric type."""
        return KPIType.TEMPORAL_NOISE

    def get_supported_metrics(self) -> Set[KPIType]:
        """Return all supported metrics."""
        return self.supported_metrics

    def get_description(self) -> str:
        """Return metric description."""
        return "Temporal Signal-to-Noise Ratio and Frame-to-Frame Noise"

    def is_chart_agnostic(self) -> bool:
        """Temporal noise can be measured on any static scene."""
        return True

    def requires_reference_data(self) -> bool:
        """Does not require reference data."""
        return False

    def _align_frames(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """
        Align frames using ECC (Enhanced Correlation Coefficient) algorithm.

        Args:
            frames: List of frame images

        Returns:
            List of aligned frames
        """
        if len(frames) < 2:
            return frames

        # Use first frame as reference
        reference = frames[0]
        if len(reference.shape) == 3:
            reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
        else:
            reference_gray = reference

        aligned = [frames[0]]  # First frame is reference

        for i in range(1, len(frames)):
            current = frames[i]
            if len(current.shape) == 3:
                current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
            else:
                current_gray = current

            # Find transformation using ECC
            warp_matrix = np.eye(2, 3, dtype=np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.001)

            try:
                _, warp_matrix = cv2.findTransformECC(
                    reference_gray, current_gray, warp_matrix,
                    cv2.MOTION_EUCLIDEAN, criteria
                )

                # Apply transformation
                h, w = current.shape[:2]
                aligned_frame = cv2.warpAffine(
                    current, warp_matrix, (w, h),
                    flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
                )
                aligned.append(aligned_frame)
            except:
                # If alignment fails, use original frame
                print(f"Warning: Frame {i} alignment failed, using original", file=sys.stderr)
                aligned.append(current)

        return aligned


    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.TEMPORAL_NOISE,
                  **kwargs) -> Any:
        """
        Calculate Temporal Noise metric.

        Args:
            image: List of image arrays or single image array
            patches: List of patch dictionaries (optional for full frame)            mode_context: Mode context
            is_iq_analysis: If True, return full analysis data
            metric_type: Metric type
            **kwargs: Additional arguments

        Returns:
            float: Temporal SNR dB (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            frames = []

            if isinstance(image, list):
                frames = image
            elif isinstance(image, np.ndarray):
                frames = [image]

            if len(frames) < 2:
                # Cannot calculate temporal noise with < 2 frames
                print("Warning: Need at least 2 frames for temporal noise calculation.", file=sys.stderr)
                if is_iq_analysis:
                    return {
                        'temporal_snr_db': 0.0,
                        'spatial_snr_db': 0.0,
                        'temporal_to_spatial_ratio': 0.0,
                        'frame_count': len(frames)
                    }
                return 0.0

            # Align frames using ECC algorithm (ISO 15739 requirement)
            print(f"Aligning {len(frames)} frames for temporal noise analysis...", file=sys.stderr)
            aligned_frames = self._align_frames(frames)

            # Convert to float for calculation
            frames_float = [f.astype(np.float32) for f in aligned_frames]
            stack = np.stack(frames_float, axis=0)

            # Calculate temporal mean and std across all frames
            temporal_mean = np.mean(stack, axis=0)
            temporal_std = np.std(stack, axis=0, ddof=1)  # Sample std (N-1)

            # Avoid division by zero
            epsilon = 1e-10
            temporal_std_safe = temporal_std + epsilon

            # Temporal SNR per pixel
            temporal_snr_map = temporal_mean / temporal_std_safe
            temporal_snr_db_map = 20 * np.log10(temporal_snr_map + epsilon)

            # Calculate per-channel temporal SNR if color image
            if len(temporal_mean.shape) == 3 and temporal_mean.shape[2] == 3:
                temporal_snr_r = np.mean(temporal_snr_db_map[:, :, 0])
                temporal_snr_g = np.mean(temporal_snr_db_map[:, :, 1])
                temporal_snr_b = np.mean(temporal_snr_db_map[:, :, 2])

                # Luminance temporal SNR (Y channel)
                Y_mean = 0.299*temporal_mean[:,:,0] + 0.587*temporal_mean[:,:,1] + 0.114*temporal_mean[:,:,2]
                Y_std = 0.299*temporal_std[:,:,0] + 0.587*temporal_std[:,:,1] + 0.114*temporal_std[:,:,2]
                Y_snr = Y_mean / (Y_std + epsilon)
                temporal_snr_luma_db = 20 * np.log10(np.mean(Y_snr) + epsilon)
            else:
                # Grayscale
                temporal_snr_r = temporal_snr_g = temporal_snr_b = np.mean(temporal_snr_db_map)
                temporal_snr_luma_db = np.mean(temporal_snr_db_map)

            # Average temporal SNR
            avg_temporal_snr_db = float(temporal_snr_luma_db)

            # Spatial SNR from first frame (single frame spatial noise)
            # Use patch-based approach for better spatial noise estimate
            first_frame = aligned_frames[0].astype(float)

            if len(first_frame.shape) == 3:
                # Convert to luminance for spatial noise
                Y_frame = 0.299*first_frame[:,:,0] + 0.587*first_frame[:,:,1] + 0.114*first_frame[:,:,2]
            else:
                Y_frame = first_frame

            # Calculate spatial noise using sliding window
            patch_size = 64
            spatial_stds = []
            h, w = Y_frame.shape[:2] if len(Y_frame.shape) == 2 else Y_frame.shape

            for y in range(0, h - patch_size, patch_size):
                for x in range(0, w - patch_size, patch_size):
                    patch = Y_frame[y:y+patch_size, x:x+patch_size]
                    spatial_stds.append(np.std(patch))

            spatial_noise = np.mean(spatial_stds) if spatial_stds else 0
            spatial_mean = np.mean(Y_frame)
            spatial_snr = spatial_mean / (spatial_noise + epsilon)
            spatial_snr_db = float(20 * np.log10(spatial_snr + epsilon))

            # Temporal to spatial ratio
            ratio = avg_temporal_snr_db / spatial_snr_db if spatial_snr_db > 0 else 0.0

            if not is_iq_analysis:
                return avg_temporal_snr_db
            else:
                return {
                    'temporal_snr_db': avg_temporal_snr_db,
                    'temporal_snr_luma_db': float(temporal_snr_luma_db),
                    'temporal_snr_r_db': float(temporal_snr_r),
                    'temporal_snr_g_db': float(temporal_snr_g),
                    'temporal_snr_b_db': float(temporal_snr_b),
                    'spatial_snr_db': spatial_snr_db,
                    'temporal_to_spatial_ratio': float(ratio),
                    'frame_count': len(frames),
                    'frames_aligned': True,
                    'temporal_noise_map_mean': float(np.mean(temporal_mean)),
                    'temporal_noise_map_std': float(np.mean(temporal_std))
                }

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'temporal_snr_db': 0.0}
            return 0.0
