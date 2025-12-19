"""
Chart Processors Package.

Provides a factory-based architecture for handling different chart types
with automatic detection, KPI calculation, and visualization.

Usage:
    from chart_processors import ChartProcessorFactory
    from pathlib import Path

    # Initialize factory (auto-registers all processors)
    ChartProcessorFactory.initialize()

    # Create processor
    processor = ChartProcessorFactory.create('mcc', output_dir=Path('output'))

    # Use processor
    detection_result = processor.detect_regions(image, image_path)
    kpi_results = processor.calculate_kpis(image_path, detection_result['regions'])
    viz_path = processor.visualize_results(kpi_results, 'chart_name', timestamp)
"""

from .base import ChartProcessor
from .factory import ChartProcessorFactory
from .mcc_processor import MCCChartProcessor
from .esfr_processor import eSFRChartProcessor
from .dynamic_range_processor import DynamicRangeChartProcessor
from .uniformity_processor import UniformityChartProcessor
from .texture_processor import TextureChartProcessor

# Auto-register all processors
ChartProcessorFactory.register('mcc', MCCChartProcessor)
ChartProcessorFactory.register('esfr', eSFRChartProcessor)
ChartProcessorFactory.register('dynamic_range', DynamicRangeChartProcessor)
ChartProcessorFactory.register('uniformity', UniformityChartProcessor)
ChartProcessorFactory.register('texture', TextureChartProcessor)

__all__ = [
    'ChartProcessor',
    'ChartProcessorFactory',
    'MCCChartProcessor',
    'eSFRChartProcessor',
    'DynamicRangeChartProcessor',
    'UniformityChartProcessor',
    'TextureChartProcessor',
]

__version__ = '1.0.0'

