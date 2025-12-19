"""
Texture Blur Calculator for Spilled Coins / Dead Leaves charts.

Implements texture blur metric (inverse of acutance).
"""

import sys
import numpy as np
from typing import Any, Optional, Dict, Union, List

from metrices.base import MetricCalculator
from metrices.types import KPIType, ModeContext


class TextureBlurCalculator(MetricCalculator):
    """
    Calculator for Texture Blur metric.
    
    Texture blur is the inverse of texture acutance, providing
    a measure of how much blur is present in texture regions.
    
    Based on proposed ISO standard for texture blur measurements.
    """
    
    def __init__(self, **config):
        """
        Initialize Texture Blur calculator.
        
        Args:
            **config: Additional configuration
        """
        super().__init__(**config)
    
    def get_metric_type(self) -> KPIType:
        """Return TEXTURE_BLUR metric type."""
        return KPIType.TEXTURE_BLUR
    
    def get_description(self) -> str:
        """Return metric description."""
        return "Texture Blur - inverse of texture acutance"
    
    def is_chart_agnostic(self) -> bool:
        """Texture blur is specific to random pattern charts."""
        return False
    
    def requires_reference_data(self) -> bool:
        """Texture blur does not require reference color data."""
        return False
    
    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  acutance_data: Optional[Dict] = None,
                  **kwargs) -> Any:
        """
        Calculate Texture Blur metric.
        
        Args:
            image: Input image as numpy array
            patches: ROI for the random pattern region            mode_context: Mode context (not used for texture blur)
            is_iq_analysis: If True, return full analysis data
            acutance_data: Pre-calculated acutance data
            **kwargs: Additional arguments
            
        Returns:
            float: Blur value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        try:
            # If acutance data not provided, calculate it
            if acutance_data is None:
                from .texture_acutance_calculator import TextureAcutanceCalculator
                acutance_calc = TextureAcutanceCalculator(**self.config)
                acutance_data = acutance_calc.calculate(
                    image_path, patches, output_folder,
                    mode_context, is_iq_analysis=True, **kwargs
                )
            
            # Extract acutance value
            acutance = acutance_data.get('acutance', 1.0)
            
            # Calculate blur as inverse of acutance
            # Add small epsilon to avoid division by zero
            blur = 1.0 / (acutance + 1e-6)
            
            if not is_iq_analysis:
                return blur
            else:
                return {
                    'blur': blur,
                    'acutance': acutance,
                    'acutance_data': acutance_data
                }
        
        except Exception as e:
            print(f"Error calculating Texture Blur: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            
            if is_iq_analysis:
                return {
                    'blur': 1.0,
                    'error': str(e)
                }
            return 1.0

