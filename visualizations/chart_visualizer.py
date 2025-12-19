"""
Chart Visualizer - Decoupled visualization layer for chart processors.

This module provides a clean separation between chart processing logic
and visualization rendering. The ChartVisualizer class consumes KPI results
from chart processors and generates visualizations.
"""

from typing import Dict, List, Any, Optional
from pathlib import Path
import numpy as np

from .visualization_utils import (
    create_detection_visualization,
    create_mcc_results_visualization,
    create_esfr_results_visualization,
    create_texture_results_visualization,
    create_dynamic_range_results_visualization,
)


class ChartVisualizer:
    """
    Visualization layer for chart processors.

    This class is responsible for rendering visualizations based on
    chart detection results and KPI calculations. It maintains separation
    from the chart processing logic.
    """

    def __init__(self, output_dir: Path):
        """
        Initialize the chart visualizer.

        Args:
            output_dir: Directory to save visualization outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Map chart types to their visualization functions
        self._results_viz_map = {
            'mcc': create_mcc_results_visualization,
            'esfr': create_esfr_results_visualization,
            'texture': create_texture_results_visualization,
            'dynamic_range': create_dynamic_range_results_visualization,
            'uniformity': self._create_uniformity_results_visualization,
        }

    def visualize_detection(
        self,
        image: np.ndarray,
        detection_result: Dict[str, Any],
        chart_type: str,
        chart_name: str,
        timestamp: str
    ) -> str:
        """
        Create visualization of detected regions.

        Args:
            image: Original image (BGR format)
            detection_result: Result from processor.detect_regions()
            chart_type: Type of chart ('mcc', 'esfr', 'dynamic_range', etc.)
            chart_name: Name of the chart (for filename)
            timestamp: Timestamp string for filename

        Returns:
            Path to saved visualization image
        """
        output_path = self.output_dir / f"{chart_name}_{chart_type}_detection_{timestamp}.png"

        create_detection_visualization(
            image=image,
            regions=detection_result.get('regions', []),
            chart_boundary=detection_result.get('roi'),
            chart_type=chart_type,
            output_path=str(output_path)
        )

        return str(output_path)

    def visualize_results(
        self,
        kpi_results: Dict[str, Any],
        chart_type: str,
        chart_name: str,
        timestamp: str
    ) -> str:
        """
        Create chart-specific visualization of KPI results.

        Args:
            kpi_results: Results from processor.calculate_kpis()
            chart_type: Type of chart ('mcc', 'esfr', 'dynamic_range', etc.)
            chart_name: Name of the chart (for filename)
            timestamp: Timestamp string for filename

        Returns:
            Path to saved visualization image
        """
        output_path = self.output_dir / f"{chart_name}_{chart_type}_iq_analysis_{timestamp}.png"

        # Get the appropriate visualization function for this chart type
        viz_func = self._results_viz_map.get(chart_type)

        if viz_func is None:
            raise ValueError(f"No visualization function registered for chart type: {chart_type}")

        # Call the chart-specific visualization function
        viz_func(kpi_results, str(output_path))

        return str(output_path)

    def _create_uniformity_results_visualization(
        self,
        kpi_results: Dict[str, Any],
        output_path: str
    ) -> None:
        """
        Create uniformity results visualization.

        Uses the existing viz_uniformity module to create comprehensive
        uniformity analysis visualizations.

        Args:
            kpi_results: KPI calculation results
            output_path: Path to save visualization
        """
        from .viz_uniformity import visualize_uniformity_analysis

        # Extract uniformity data and image path from kpi_results
        uniformity_data = kpi_results.get('uniformity')
        image_path = kpi_results.get('_image_path', '')

        if uniformity_data is None:
            print("[WARN] No uniformity data available for visualization")
            return

        if not image_path:
            print("[WARN] Image path not found in kpi_results")
            return

        # Get gamma from metadata or use default
        gamma = uniformity_data.get('metadata', {}).get('gamma', 0.5)

        # Create visualization using existing viz_uniformity module
        visualize_uniformity_analysis(
            image_path=image_path,
            uniformity_data=uniformity_data,
            output_path=output_path,
            gamma=gamma
        )


__all__ = ['ChartVisualizer']
