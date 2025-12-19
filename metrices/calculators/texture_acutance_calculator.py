"""
Texture Acutance Calculator for Spilled Coins / Dead Leaves charts.

Implements CPIQ (Camera Phone Image Quality) texture acutance metric.
"""

import sys
from typing import Any, Optional, Dict, Union, List
import numpy as np

from metrices.base import MetricCalculator
from metrices.types import KPIType, ModeContext


class TextureAcutanceCalculator(MetricCalculator):
    """
    Calculator for Texture Acutance using CPIQ methodology.
    
    Texture acutance is a perceptual sharpness metric that weights
    the MTF curve based on human visual system sensitivity.
    
    Based on IEEE CPIQ (Camera Phone Image Quality) standards.
    """
    
    def __init__(self, **config):
        """
        Initialize Texture Acutance calculator.
        
        Args:
            **config: Additional configuration
        """
        super().__init__(**config)
    
    def get_metric_type(self) -> KPIType:
        """Return TEXTURE_ACUTANCE metric type."""
        return KPIType.TEXTURE_ACUTANCE
    
    def get_description(self) -> str:
        """Return metric description."""
        return "CPIQ Texture Acutance - perceptual sharpness metric for random patterns"
    
    def is_chart_agnostic(self) -> bool:
        """Texture acutance is specific to random pattern charts."""
        return False
    
    def requires_reference_data(self) -> bool:
        """Texture acutance does not require reference color data."""
        return False
    
    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  mtf_data: Optional[Dict] = None,
                  **kwargs) -> Any:
        """
        Calculate Texture Acutance metric.
        
        Args:
            image: Input image as numpy array
            patches: ROI for the random pattern region            mode_context: Mode context (not used for texture acutance)
            is_iq_analysis: If True, return full analysis data
            mtf_data: Pre-calculated MTF data (from TextureMTFCalculator)
            **kwargs: Additional arguments
            
        Returns:
            float: Acutance value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        try:
            # If MTF data not provided, calculate it
            if mtf_data is None:
                from .texture_mtf_calculator import TextureMTFCalculator
                mtf_calc = TextureMTFCalculator(**self.config)
                mtf_data = mtf_calc.calculate(
                    image_path, patches, output_folder,
                    mode_context, is_iq_analysis=True, **kwargs
                )
            
            # Extract MTF curve
            mtf_curve = mtf_data.get('mtf_curve', {})
            frequencies = np.array(mtf_curve.get('frequencies', []))
            mtf_values = np.array(mtf_curve.get('mtf_values', []))
            
            if len(frequencies) == 0 or len(mtf_values) == 0:
                raise ValueError("No MTF data available for acutance calculation")
            
            # Calculate CPIQ acutance
            acutance = self._calculate_cpiq_acutance(frequencies, mtf_values)
            
            # Calculate SQF (Subjective Quality Factor) as well
            sqf = self._calculate_sqf(frequencies, mtf_values)
            
            if not is_iq_analysis:
                return acutance
            else:
                return {
                    'acutance': acutance,
                    'sqf': sqf,
                    'mtf_data': mtf_data,
                    'weighted_mtf': self._get_weighted_mtf(frequencies, mtf_values)
                }
        
        except Exception as e:
            print(f"Error calculating Texture Acutance: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            
            if is_iq_analysis:
                return {
                    'acutance': 1.0,
                    'sqf': 1.0,
                    'error': str(e)
                }
            return 1.0
    
    def _calculate_cpiq_acutance(self, frequencies: np.ndarray, 
                                 mtf_values: np.ndarray) -> float:
        """
        Calculate CPIQ texture acutance.
        
        Acutance is a weighted integral of the MTF curve.
        
        Args:
            frequencies: Frequency array (cycles/pixel)
            mtf_values: MTF values
            
        Returns:
            Acutance value
        """
        # CPIQ acutance uses a weighting function based on human visual system
        # Typical formula: Acutance = integral(MTF(f) * CSF(f) * df)
        # where CSF is the Contrast Sensitivity Function
        
        # Simplified CSF weighting (peaks around 4-8 cycles/degree)
        # For digital images, we use cycles/pixel
        csf_weights = self._csf_weighting(frequencies)
        
        # Weighted integral
        weighted_mtf = mtf_values * csf_weights
        
        # Trapezoidal integration
        if len(frequencies) > 1:
            acutance = np.trapz(weighted_mtf, frequencies)
        else:
            acutance = weighted_mtf[0] if len(weighted_mtf) > 0 else 0.0
        
        return float(acutance)
    
    def _csf_weighting(self, frequencies: np.ndarray) -> np.ndarray:
        """
        Calculate Contrast Sensitivity Function weighting.
        
        Args:
            frequencies: Frequency array (cycles/pixel)
            
        Returns:
            CSF weights
        """
        # Simplified CSF model (Gaussian-like peak)
        # Peak around 0.1-0.2 cycles/pixel for typical viewing distances
        peak_freq = 0.15
        sigma = 0.1
        
        csf = np.exp(-((frequencies - peak_freq) ** 2) / (2 * sigma ** 2))
        
        # Normalize
        if np.max(csf) > 0:
            csf = csf / np.max(csf)
        
        return csf
    
    def _calculate_sqf(self, frequencies: np.ndarray, 
                      mtf_values: np.ndarray) -> float:
        """
        Calculate Subjective Quality Factor.
        
        Args:
            frequencies: Frequency array (cycles/pixel)
            mtf_values: MTF values
            
        Returns:
            SQF value
        """
        # SQF is similar to acutance but with different weighting
        # SQF = integral(MTF(f)^2 * CSF(f) * df)
        
        csf_weights = self._csf_weighting(frequencies)
        weighted_mtf = (mtf_values ** 2) * csf_weights
        
        if len(frequencies) > 1:
            sqf = np.trapz(weighted_mtf, frequencies)
        else:
            sqf = weighted_mtf[0] if len(weighted_mtf) > 0 else 0.0
        
        return float(sqf)
    
    def _get_weighted_mtf(self, frequencies: np.ndarray, 
                         mtf_values: np.ndarray) -> Dict:
        """
        Get weighted MTF data for visualization.
        
        Args:
            frequencies: Frequency array
            mtf_values: MTF values
            
        Returns:
            Dictionary with weighted MTF data
        """
        csf_weights = self._csf_weighting(frequencies)
        weighted_mtf = mtf_values * csf_weights
        
        return {
            'frequencies': frequencies.tolist(),
            'weighted_mtf': weighted_mtf.tolist(),
            'csf_weights': csf_weights.tolist()
        }

