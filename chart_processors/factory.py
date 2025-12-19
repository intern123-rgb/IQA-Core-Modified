"""
Factory for creating chart processors with JSON configuration support.

This module provides the ChartProcessorFactory class that creates
appropriate chart processor instances based on chart type, with
support for both JSON-based configuration and programmatic usage.
"""

import json
from pathlib import Path
from typing import Dict, Type, List, Optional, Any

from .base import ChartProcessor


class ChartProcessorFactory:
    """
    Factory for creating chart processor instances.

    Supports:
    - Registration of chart processor classes
    - JSON configuration loading (optional)
    - Programmatic configuration
    - Dynamic processor creation
    - Chart type discovery and introspection
    - Auto-initialization without config files
    """

    # Registry of chart type -> processor class
    _processors: Dict[str, Type[ChartProcessor]] = {}

    # Configuration loaded from JSON
    _config: Dict[str, Any] = {}

    # Flag to track if auto-registration has been performed
    _auto_registered: bool = False
    
    @classmethod
    def register(cls, chart_type: str, processor_class: Type[ChartProcessor]):
        """
        Register a chart processor class.
        
        Args:
            chart_type: Chart type identifier (e.g., 'mcc', 'esfr')
            processor_class: ChartProcessor subclass to register
        
        Example:
            ChartProcessorFactory.register('mcc', MCCChartProcessor)
        """
        if not issubclass(processor_class, ChartProcessor):
            raise TypeError(
                f"{processor_class.__name__} must inherit from ChartProcessor"
            )
        
        cls._processors[chart_type] = processor_class
        print(f"[FACTORY] Registered processor: {chart_type} -> {processor_class.__name__}")
    
    @classmethod
    def load_config(cls, config_path: str):
        """
        Load configuration from JSON file.
        
        Args:
            config_path: Path to JSON configuration file
        
        Example JSON structure:
        {
            "charts": {
                "mcc": {
                    "display_name": "MacBeth Color Checker",
                    "enabled": true,
                    "settings": {...}
                },
                ...
            }
        }
        """
        config_file = Path(config_path)
        
        if not config_file.exists():
            print(f"[FACTORY] Config file not found: {config_path}")
            print(f"[FACTORY] Using default configuration")
            cls._config = {}
            return
        
        try:
            with open(config_file, 'r') as f:
                cls._config = json.load(f)
            print(f"[FACTORY] Loaded configuration from: {config_path}")
        except json.JSONDecodeError as e:
            print(f"[FACTORY] Error parsing JSON config: {e}")
            print(f"[FACTORY] Using default configuration")
            cls._config = {}
    
    @classmethod
    def create(cls, chart_type: str, output_dir: Path, **kwargs) -> ChartProcessor:
        """
        Create a chart processor instance.
        
        Args:
            chart_type: Chart type identifier
            output_dir: Output directory for results
            **kwargs: Additional arguments passed to processor constructor
        
        Returns:
            ChartProcessor instance
        
        Raises:
            ValueError: If chart type is not registered
        
        Example:
            processor = ChartProcessorFactory.create(
                'dynamic_range',
                output_dir=Path('output'),
                enable_manual_marking=True
            )
        """
        if chart_type not in cls._processors:
            raise ValueError(
                f"Unknown chart type: '{chart_type}'. "
                f"Supported types: {cls.get_supported_types()}"
            )
        
        # Get chart-specific config from JSON
        chart_config = cls._get_chart_config(chart_type)
        
        # Merge JSON config with kwargs (kwargs take precedence)
        merged_config = {**chart_config, **kwargs}
        
        # Create processor instance
        processor_class = cls._processors[chart_type]
        processor = processor_class(output_dir, config=merged_config)
        
        return processor
    
    @classmethod
    def get_supported_types(cls) -> List[str]:
        """
        Get list of registered chart types.
        
        Returns:
            List of chart type identifiers
        """
        return list(cls._processors.keys())
    
    @classmethod
    def is_registered(cls, chart_type: str) -> bool:
        """
        Check if a chart type is registered.
        
        Args:
            chart_type: Chart type identifier
        
        Returns:
            True if registered, False otherwise
        """
        return chart_type in cls._processors
    
    @classmethod
    def auto_register_all(cls, silent: bool = False):
        """
        Automatically register all available chart processors.

        This method imports and registers all built-in chart processors
        without requiring a configuration file. Useful for programmatic
        usage and runtime discovery.

        Args:
            silent: If True, suppress registration messages

        Example:
            factory = ChartProcessorFactory()
            factory.auto_register_all()
            available = factory.get_all_available_charts()
        """
        if cls._auto_registered:
            if not silent:
                print("[FACTORY] Processors already auto-registered")
            return

        # Import and register all built-in processors
        try:
            from .mcc_processor import MCCChartProcessor
            from .esfr_processor import eSFRChartProcessor
            from .dynamic_range_processor import DynamicRangeChartProcessor

            # Store original print state
            import sys
            import io

            old_stdout = None
            if silent:
                # Suppress registration messages
                old_stdout = sys.stdout
                sys.stdout = io.StringIO()

            try:
                cls.register('mcc', MCCChartProcessor)
                cls.register('esfr', eSFRChartProcessor)
                cls.register('dynamic_range', DynamicRangeChartProcessor)
                cls._auto_registered = True
            finally:
                if silent and old_stdout is not None:
                    sys.stdout = old_stdout

            if not silent:
                print(f"[FACTORY] Auto-registered {len(cls._processors)} chart processors")

        except ImportError as e:
            print(f"[FACTORY] Error auto-registering processors: {e}")

    @classmethod
    def get_all_available_charts(cls) -> List[Dict[str, Any]]:
        """
        Get metadata for all registered chart types.

        Returns a list of dictionaries, each containing comprehensive
        information about a registered chart type including supported
        KPIs, display name, description, and default configuration.

        Returns:
            List of chart metadata dictionaries, each containing:
                - type: Chart type identifier
                - display_name: Human-readable name
                - description: Chart description
                - supported_kpis: List of supported KPI types (as strings)
                - supports_manual_marking: Whether manual marking is supported
                - default_config: Default configuration settings
                - processor_class: Name of the processor class

        Example:
            charts = ChartProcessorFactory.get_all_available_charts()
            for chart in charts:
                print(f"{chart['display_name']}: {chart['supported_kpis']}")
        """
        available_charts = []

        for chart_type, processor_class in cls._processors.items():
            # Create a temporary instance to get metadata
            # Use a dummy output directory
            temp_processor = processor_class(output_dir=Path('.'), config={})

            chart_info = {
                'type': chart_type,
                'display_name': temp_processor.get_display_name(),
                'description': temp_processor.get_description(),
                'supported_kpis': [kpi.value for kpi in temp_processor.get_supported_kpis()],
                'supports_manual_marking': temp_processor.supports_manual_marking(),
                'default_config': temp_processor.get_default_config(),
                'processor_class': processor_class.__name__,
            }

            available_charts.append(chart_info)

        return available_charts

    @classmethod
    def get_chart_metadata(cls, chart_type: str) -> Dict[str, Any]:
        """
        Get metadata for a specific chart type without creating a processor.

        Args:
            chart_type: Chart type identifier

        Returns:
            Dictionary containing chart metadata

        Raises:
            ValueError: If chart type is not registered

        Example:
            metadata = ChartProcessorFactory.get_chart_metadata('mcc')
            print(f"Supported KPIs: {metadata['supported_kpis']}")
        """
        if chart_type not in cls._processors:
            raise ValueError(
                f"Unknown chart type: '{chart_type}'. "
                f"Supported types: {cls.get_supported_types()}"
            )

        processor_class = cls._processors[chart_type]
        temp_processor = processor_class(output_dir=Path('.'), config={})

        return {
            'type': chart_type,
            'display_name': temp_processor.get_display_name(),
            'description': temp_processor.get_description(),
            'supported_kpis': [kpi.value for kpi in temp_processor.get_supported_kpis()],
            'supports_manual_marking': temp_processor.supports_manual_marking(),
            'default_config': temp_processor.get_default_config(),
            'processor_class': processor_class.__name__,
        }

    @classmethod
    def initialize(cls, silent: bool = False):
        """
        Initialize the factory with auto-registration of all processors.

        This is the default initialization method that sets up the factory
        for programmatic use without requiring external configuration files.

        Args:
            silent: If True, suppress initialization messages

        Example:
            ChartProcessorFactory.initialize()
            processor = ChartProcessorFactory.create('mcc', output_dir=Path('output'))
        """
        cls.auto_register_all(silent=silent)
        if not silent:
            print(f"[FACTORY] Initialized with auto-registration")
            print(f"[FACTORY] Available chart types: {cls.get_supported_types()}")

    @classmethod
    def initialize_without_config(cls, silent: bool = False):
        """
        Initialize the factory without a configuration file.

        This is an alias for initialize() for backward compatibility.

        Args:
            silent: If True, suppress initialization messages

        Example:
            ChartProcessorFactory.initialize_without_config()
            processor = ChartProcessorFactory.create('mcc', output_dir=Path('output'))
        """
        cls.initialize(silent=silent)

    @classmethod
    def _get_chart_config(cls, chart_type: str) -> Dict[str, Any]:
        """
        Get configuration for a specific chart type from loaded JSON.

        Args:
            chart_type: Chart type identifier

        Returns:
            Configuration dictionary for the chart type
        """
        if not cls._config:
            return {}

        charts_config = cls._config.get('charts', {})
        return charts_config.get(chart_type, {}).get('settings', {})

