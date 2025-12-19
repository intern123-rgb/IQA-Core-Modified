"""
Luminance Uniformity Calculator.

Calculates luminance uniformity metrics including center, corners, and edges analysis.
"""

import numpy as np
from typing import Dict, Any, Union, List
from skimage import io
from skimage.filters import gaussian


class LuminanceUniformityCalculator:
    """
    Calculator for luminance uniformity metrics.
    
    Analyzes luminance distribution across the image to detect vignetting
    and non-uniform illumination patterns.
    """
    
    def __init__(self, corner_size_percent: float = 2.0):
        """
        Initialize luminance uniformity calculator.
        
        Args:
            corner_size_percent: Size of corner regions as % of image height
        """
        self.corner_size_percent = corner_size_percent
    
    def calculate(
        self,
        image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  is_iq_analysis: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate luminance uniformity metrics.
        
        Args:
            image: Input image as numpy array            is_iq_analysis: Return comprehensive data if True
            **kwargs: Additional arguments (for API compatibility)
        
        Returns:
            Luminance uniformity analysis results
        """
        # Load image
        image = image
        if image.dtype == np.uint16:
            image = image / 65535.0
        elif image.dtype == np.uint8:
            image = image / 255.0
        
        height, width = image.shape[:2]
        
        # Calculate luminance (Rec. 709)
        luminance = 0.2126 * image[:, :, 0] + 0.7152 * image[:, :, 1] + 0.0722 * image[:, :, 2]
        
        # Smooth luminance for contour analysis
        smoothed_luminance = gaussian(luminance, sigma=3)
        
        # Calculate region sizes
        corner_size = max(int(height * self.corner_size_percent / 100), 32)
        edge_width = max(int(width * 0.02), 10)  # 2% for edges
        
        # Analyze luminance
        result = self._analyze_luminance(
            smoothed_luminance, corner_size, edge_width, height, width
        )
        
        if not is_iq_analysis:
            # Return single score (corner uniformity percentage)
            return result['corners']['worst_percent']
        
        # Return comprehensive data
        result['smoothed_luminance'] = smoothed_luminance
        result['metadata'] = {
            'image_size': (width, height),
            'corner_size_pixels': corner_size,
            'edge_width_pixels': edge_width
        }
        
        return result
    
    def _analyze_luminance(
        self,
        smoothed_luminance: np.ndarray,
        corner_size: int,
        edge_width: int,
        height: int,
        width: int
    ) -> Dict[str, Any]:
        """Analyze luminance uniformity."""
        # Find maximum and its location
        max_value = np.max(smoothed_luminance)
        max_loc = np.unravel_index(np.argmax(smoothed_luminance), smoothed_luminance.shape)
        max_loc_xy = (max_loc[1], max_loc[0])  # Convert to (x, y)
        
        # Calculate corner values
        ul = smoothed_luminance[:corner_size, :corner_size].mean()
        ur = smoothed_luminance[:corner_size, -corner_size:].mean()
        ll = smoothed_luminance[-corner_size:, :corner_size].mean()
        lr = smoothed_luminance[-corner_size:, -corner_size:].mean()
        
        corner_values = [ul, ur, ll, lr]
        corner_mean = np.mean(corner_values)
        corner_worst = np.min(corner_values)
        
        # Calculate edge values
        left = smoothed_luminance[:, :edge_width].mean()
        right = smoothed_luminance[:, -edge_width:].mean()
        top = smoothed_luminance[:edge_width, :].mean()
        bottom = smoothed_luminance[-edge_width:, :].mean()
        
        edge_values = [left, right, top, bottom]
        edge_mean = np.mean(edge_values)
        edge_worst = np.min(edge_values)
        
        # Calculate center value (10% of image)
        center_h_start = int(height * 0.45)
        center_h_end = int(height * 0.55)
        center_w_start = int(width * 0.45)
        center_w_end = int(width * 0.55)
        center_value = smoothed_luminance[center_h_start:center_h_end, center_w_start:center_w_end].mean()
        
        return {
            'max_value': float(max_value),
            'max_location': max_loc_xy,
            'corners': {
                'ul': float(ul),
                'ur': float(ur),
                'll': float(ll),
                'lr': float(lr),
                'mean': float(corner_mean),
                'worst': float(corner_worst),
                'mean_percent': float(corner_mean / max_value * 100),
                'worst_percent': float(corner_worst / max_value * 100)
            },
            'edges': {
                'left': float(left),
                'right': float(right),
                'top': float(top),
                'bottom': float(bottom),
                'mean': float(edge_mean),
                'worst': float(edge_worst),
                'mean_percent': float(edge_mean / max_value * 100),
                'worst_percent': float(edge_worst / max_value * 100)
            },
            'center': float(center_value),
            'smoothed_map': smoothed_luminance
        }

