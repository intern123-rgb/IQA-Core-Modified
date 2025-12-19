"""Uniformity Profile Calculator."""

import sys
import cv2
import numpy as np
from typing import Any, Optional, Set, Dict, Union, List

from ..base import MetricCalculator
from ..types import KPIType, ModeContext


class UniformityProfileCalculator(MetricCalculator):
    """
    Calculator for uniformity profile metrics.

    Extracts uniformity profiles along diagonal and center line paths
    for detailed spatial analysis.
    """

    def __init__(self, num_patches: int = 10, **config):
        """
        Initialize uniformity profile calculator.

        Args:
            num_patches: Number of patches per dimension for profile extraction
            **config: Additional configuration
        """
        super().__init__(**config)
        self.num_patches = num_patches
        self.supported_metrics: Set[KPIType] = {KPIType.UNIFORMITY_PROFILE}

    def get_metric_type(self) -> KPIType:
        return KPIType.UNIFORMITY_PROFILE

    def get_supported_metrics(self) -> Set[KPIType]:
        return self.supported_metrics

    def get_description(self) -> str:
        return "Uniformity Profiles (Diagonal and Center Lines)"

    def is_chart_agnostic(self) -> bool:
        return True

    def requires_reference_data(self) -> bool:
        return False

    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  metric_type: KPIType = KPIType.UNIFORMITY_PROFILE,
                  **kwargs) -> Any:
        """
        Calculate uniformity profile metrics.

        Args:
            image: Input image as numpy array
        """
        if metric_type not in self.supported_metrics:
            raise ValueError(f"Unsupported metric: {metric_type}")

        try:
            if image is None:
                raise ValueError("No image provided")

            # Handle list
            if isinstance(image, list):
                image = image[0]

            # Ensure float
            if image.dtype == np.uint16:
                img_float = image.astype(float) / 65535.0
            elif image.dtype == np.uint8:
                img_float = image.astype(float) / 255.0
            else:
                img_float = image.astype(float)

            height, width = img_float.shape[:2]

            # Calculate luminance (Rec. 709)
            if len(img_float.shape) == 3:
                luminance = 0.2126 * img_float[:, :, 0] + 0.7152 * img_float[:, :, 1] + 0.0722 * img_float[:, :, 2]
            else:
                luminance = img_float

            # Calculate profiles
            result = self._calculate_uniformity_profiles(img_float, luminance, height, width)

            if not is_iq_analysis:
                # Return single score (variation in diagonal UL-LR luminance profile)
                y_profile = np.array(result['diagonal_ul_lr']['Y'])
                if len(y_profile) > 0:
                    max_val = np.max(y_profile)
                    if max_val > 0:
                        variation = (max_val - np.min(y_profile)) / max_val * 100.0
                    else:
                        variation = 0.0
                else:
                    variation = 0.0
                return float(variation)
            else:
                result['metadata'] = {
                    'image_size': (width, height),
                    'num_patches': self.num_patches
                }
                return result

        except Exception as e:
            print(f"Error calculating {metric_type.value}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            if is_iq_analysis:
                return {'diagonal_ul_lr': {'Y': []}}
            return 0.0

    def _calculate_uniformity_profiles(
        self,
        image: np.ndarray,
        luminance: np.ndarray,
        height: int,
        width: int
    ) -> Dict[str, Any]:
        """Calculate uniformity profiles along key paths."""
        num_patches = self.num_patches

        # Create patch grid
        patch_h = max(1, height // num_patches)
        patch_w = max(1, width // num_patches)

        def get_patch_means(channel):
            means = []
            for i in range(num_patches):
                for j in range(num_patches):
                    # Ensure indices are within bounds
                    y_start = i * patch_h
                    y_end = min((i + 1) * patch_h, height)
                    x_start = j * patch_w
                    x_end = min((j + 1) * patch_w, width)

                    if y_end > y_start and x_end > x_start:
                        patch = channel[y_start:y_end, x_start:x_end]
                        means.append(np.mean(patch))
                    else:
                        means.append(0.0)
            return np.array(means)

        # Get patch means for all channels
        if len(image.shape) == 3:
            r_means = get_patch_means(image[:, :, 0])
            g_means = get_patch_means(image[:, :, 1])
            b_means = get_patch_means(image[:, :, 2])
        else:
            # Grayscale, duplicate for RGB
            r_means = g_means = b_means = get_patch_means(image)

        y_means = get_patch_means(luminance)

        # Extract profiles
        # Grid is flattened: row 0 (0..N-1), row 1 (N..2N-1), etc.

        # Diagonal UL to LR: (0,0), (1,1), ..., (N-1, N-1)
        # Indices: 0, N+1, 2N+2, ...
        diag_ul_lr_indices = [i * num_patches + i for i in range(num_patches)]

        # Diagonal LL to UR: (N-1, 0), (N-2, 1), ..., (0, N-1)
        # Indices: (N-1)*N + 0, (N-2)*N + 1, ...
        # i goes 0 to N-1 (column index)
        # row index is N-1-i
        diag_ll_ur_indices = [(num_patches - 1 - i) * num_patches + i for i in range(num_patches)]

        # Horizontal Center: Row N//2
        row_idx = num_patches // 2
        horiz_center_indices = [row_idx * num_patches + i for i in range(num_patches)]

        # Vertical Center: Col N//2
        col_idx = num_patches // 2
        vert_center_indices = [i * num_patches + col_idx for i in range(num_patches)]

        def extract(source, indices):
            return source[indices].tolist() if len(source) > max(indices) else []

        return {
            'diagonal_ul_lr': {
                'R': extract(r_means, diag_ul_lr_indices),
                'G': extract(g_means, diag_ul_lr_indices),
                'B': extract(b_means, diag_ul_lr_indices),
                'Y': extract(y_means, diag_ul_lr_indices)
            },
            'diagonal_ll_ur': {
                'R': extract(r_means, diag_ll_ur_indices),
                'G': extract(g_means, diag_ll_ur_indices),
                'B': extract(b_means, diag_ll_ur_indices),
                'Y': extract(y_means, diag_ll_ur_indices)
            },
            'horizontal_center': {
                'R': extract(r_means, horiz_center_indices),
                'G': extract(g_means, horiz_center_indices),
                'B': extract(b_means, horiz_center_indices),
                'Y': extract(y_means, horiz_center_indices)
            },
            'vertical_center': {
                'R': extract(r_means, vert_center_indices),
                'G': extract(g_means, vert_center_indices),
                'B': extract(b_means, vert_center_indices),
                'Y': extract(y_means, vert_center_indices)
            }
        }
