# chart_processors/base.py
"""
Abstract base class for chart processors.

This module defines the ChartProcessor abstract base class that all
chart-specific processors must implement. This enables a clean factory
pattern for handling different chart types.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from pathlib import Path
import numpy as np

from metrices import KPIType


class ChartProcessor(ABC):
    """
    Abstract base class for chart-specific processing.

    Each chart type (MCC, eSFR, Dynamic Range, etc.) should implement
    this interface to provide:
    - Chart type identification
    - Region/patch detection
    - KPI calculation
    - Result visualization
    - Optional manual ROI marking
    """

    def __init__(self, output_dir: Path, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the chart processor.

        Args:
            output_dir: Directory to save output files
            config: Optional configuration dictionary for this chart type
        """
        self.output_dir = Path(output_dir)
        self.config = config or {}

    @abstractmethod
    def get_chart_type(self) -> str:
        """
        Return the chart type identifier.

        Returns:
            Chart type string (e.g., 'mcc', 'esfr', 'dynamic_range')
        """
        pass

    @abstractmethod
    def get_supported_kpis(self) -> List[KPIType]:
        """
        Return list of KPIs supported by this chart type.

        Returns:
            List of KPIType enums that this chart can calculate
        """
        pass

    @abstractmethod
    def identify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Identify if the image contains this specific chart type.

        This method performs chart type validation by detecting distinctive
        features of the chart (e.g., registration marks, color patches, patterns).

        Args:
            image: Input image as numpy array (BGR format)

        Returns:
            Dictionary containing:
                - 'is_valid': bool - True if image contains this chart type
                - 'confidence': float - Confidence score (0.0 to 1.0)
                - 'chart_type': str - Chart type identifier
                - 'features': dict - Detected features used for identification
                    (e.g., number of patches found, registration marks, etc.)

        Example:
            {
                'is_valid': True,
                'confidence': 0.95,
                'chart_type': 'mcc',
                'features': {
                    'patches_found': 24,
                    'chart_detected': True,
                    'aspect_ratio': 1.5,
                }
            }
        """
        pass

    @abstractmethod
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect ROI and regions within the chart.

        This method should only be called after identify() confirms the chart type.
        It extracts the chart ROI and individual regions/patches.

        Args:
            image: Input image as numpy array (BGR format)

        Returns:
            Dictionary containing:
                - 'roi': dict or BoundingBox - Overall chart ROI/boundary
                - 'regions': list - Individual patches/regions as BoundingBox objects
                - 'metadata': dict - Additional detection metadata

        Example:
            {
                'roi': BoundingBox(x=100, y=50, width=800, height=600),
                'regions': [BoundingBox(...), BoundingBox(...), ...],
                'metadata': {
                    'detection_method': 'opencv_mcc',
                    'num_regions': 24,
                }
            }
        """
        pass

    def detect_regions(self, image: np.ndarray, image_path: str) -> Dict[str, Any]:
        """
        Orchestrate chart identification and region detection.

        This is a concrete method that:
        1. Calls identify() to validate the chart type
        2. If valid, calls detect() to extract regions
        3. Returns combined results

        Args:
            image: Input image as numpy array (BGR format)
            image_path: Path to the image file (for logging/debugging)

        Returns:
            Dictionary containing:
                - 'is_valid': bool - Whether chart was identified
                - 'confidence': float - Identification confidence
                - 'regions': list - Detected regions (empty if not valid)
                - 'num_regions': int - Number of regions detected
                - 'roi': dict/BoundingBox - Chart ROI (None if not valid)
                - 'identification': dict - Full identification result
                - 'detection_metadata': dict - Detection metadata
                - 'error': str - Error message if identification failed
        """
        # Step 1: Identify chart type
        identification = self.identify(image)

        if not identification['is_valid']:
            return {
                'is_valid': False,
                'confidence': identification['confidence'],
                'regions': [],
                'num_regions': 0,
                'roi': None,
                'identification': identification,
                'detection_metadata': {},
                'error': f"Image does not appear to be a {self.get_chart_type()} chart "
                        f"(confidence: {identification['confidence']:.2f})"
            }

        # Step 2: Detect regions
        try:
            detection = self.detect(image)

            return {
                'is_valid': True,
                'confidence': identification['confidence'],
                'regions': detection.get('regions', []),
                'num_regions': len(detection.get('regions', [])),
                'roi': detection.get('roi'),
                'identification': identification,
                'detection_metadata': detection.get('metadata', {}),
            }
        except Exception as e:
            return {
                'is_valid': True,  # Chart was identified, but detection failed
                'confidence': identification['confidence'],
                'regions': [],
                'num_regions': 0,
                'roi': None,
                'identification': identification,
                'detection_metadata': {},
                'error': f"Region detection failed: {str(e)}"
            }

    @abstractmethod
    def calculate_kpis(self, image_path: str, regions: Any,
                      is_iq_analysis: bool = False) -> Dict[str, Any]:
        """
        Calculate all KPIs for this chart type.

        Args:
            image_path: Path to the image file
            regions: Detected regions from detect_regions()
            is_iq_analysis: If True, return full analysis data for plotting

        Returns:
            Dictionary mapping KPI names to results (float or dict)
        """
        pass

    def report(self, kpi_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate a report analysis based on the calculated KPIs.

        Args:
            kpi_results: Dictionary of calculated KPIs

        Returns:
            Dictionary containing report data:
                - 'summary': Textual summary of the analysis
                - 'score': Overall IQ score (0-100)
                - 'details': Detailed analysis per metric (key-value pairs for template)
                - 'status': 'PASS'/'FAIL'/'WARNING'
                - ... (any other data needed for the template)
        """
        return {
            'summary': f"Report generation not implemented for {self.get_display_name()}",
            'score': 0,
            'details': {},
            'status': 'UNKNOWN'
        }

    def supports_manual_marking(self) -> bool:
        """
        Check if this chart type supports manual ROI marking.

        Returns:
            True if manual marking is supported, False otherwise
        """
        return False

    def manual_mark_regions(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Manually mark regions/patches (optional, override if supported).

        Args:
            image: Input image as numpy array

        Returns:
            Dictionary in same format as detect_regions()

        Raises:
            NotImplementedError: If manual marking is not supported
        """
        raise NotImplementedError(
            f"{self.get_chart_type()} does not support manual marking"
        )

    def get_display_name(self) -> str:
        """
        Get human-readable display name for this chart type.

        Returns:
            Display name (e.g., 'MacBeth Color Checker')
        """
        return self.get_chart_type().upper()

    def get_description(self) -> str:
        """
        Get description of this chart type.

        Returns:
            Description string
        """
        return f"{self.get_display_name()} chart processor"

    def get_default_config(self) -> Dict[str, Any]:
        """
        Get default configuration settings for this chart type.

        Returns:
            Dictionary of default configuration settings
        """
        return {
            'debug': False,
        }

    def get_chart_info(self) -> Dict[str, Any]:
        """
        Get comprehensive information about this chart processor.

        Returns:
            Dictionary containing:
                - type: Chart type identifier
                - display_name: Human-readable name
                - description: Chart description
                - supported_kpis: List of supported KPI types (as strings)
                - supports_manual_marking: Whether manual marking is supported
                - default_config: Default configuration settings
                - current_config: Current configuration
        """
        return {
            'type': self.get_chart_type(),
            'display_name': self.get_display_name(),
            'description': self.get_description(),
            'supported_kpis': [kpi.value for kpi in self.get_supported_kpis()],
            'supports_manual_marking': self.supports_manual_marking(),
            'default_config': self.get_default_config(),
            'current_config': self.config,
        }
