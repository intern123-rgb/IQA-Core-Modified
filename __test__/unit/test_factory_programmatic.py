"""
Unit tests for ChartProcessorFactory programmatic usage.

Tests the new programmatic features that allow using the factory
without JSON configuration files.
"""

import pytest
from pathlib import Path
from chart_processors import ChartProcessorFactory
from chart_processors.base import ChartProcessor


class TestFactoryProgrammaticUsage:
    """Test programmatic usage of ChartProcessorFactory."""
    
    def setup_method(self):
        """Reset factory state before each test."""
        # Clear any existing registrations
        ChartProcessorFactory._processors = {}
        ChartProcessorFactory._config = {}
        ChartProcessorFactory._auto_registered = False
    
    def test_auto_register_all(self):
        """Test auto-registration of all built-in processors."""
        ChartProcessorFactory.auto_register_all(silent=True)
        
        # Should have registered 3 processors
        assert len(ChartProcessorFactory._processors) == 3
        assert 'mcc' in ChartProcessorFactory._processors
        assert 'esfr' in ChartProcessorFactory._processors
        assert 'dynamic_range' in ChartProcessorFactory._processors
        assert ChartProcessorFactory._auto_registered is True
    
    def test_auto_register_all_idempotent(self):
        """Test that auto_register_all can be called multiple times safely."""
        ChartProcessorFactory.auto_register_all(silent=True)
        count_first = len(ChartProcessorFactory._processors)
        
        ChartProcessorFactory.auto_register_all(silent=True)
        count_second = len(ChartProcessorFactory._processors)
        
        # Should have same count
        assert count_first == count_second == 3
    
    def test_initialize(self):
        """Test default initialization method."""
        ChartProcessorFactory.initialize(silent=True)

        # Should have registered processors
        assert len(ChartProcessorFactory._processors) > 0
        assert ChartProcessorFactory.is_registered('mcc')
        assert ChartProcessorFactory.is_registered('esfr')
        assert ChartProcessorFactory.is_registered('dynamic_range')

    def test_initialize_without_config(self):
        """Test initialization without config file (backward compatibility)."""
        ChartProcessorFactory.initialize_without_config(silent=True)

        # Should have registered processors
        assert len(ChartProcessorFactory._processors) > 0
        assert ChartProcessorFactory.is_registered('mcc')
        assert ChartProcessorFactory.is_registered('esfr')
        assert ChartProcessorFactory.is_registered('dynamic_range')
    
    def test_get_all_available_charts(self):
        """Test getting metadata for all available charts."""
        ChartProcessorFactory.auto_register_all(silent=True)
        
        available_charts = ChartProcessorFactory.get_all_available_charts()
        
        # Should return list of dicts
        assert isinstance(available_charts, list)
        assert len(available_charts) == 3
        
        # Each chart should have required metadata
        for chart in available_charts:
            assert 'type' in chart
            assert 'display_name' in chart
            assert 'description' in chart
            assert 'supported_kpis' in chart
            assert 'supports_manual_marking' in chart
            assert 'default_config' in chart
            assert 'processor_class' in chart
            
            # Verify types
            assert isinstance(chart['type'], str)
            assert isinstance(chart['display_name'], str)
            assert isinstance(chart['description'], str)
            assert isinstance(chart['supported_kpis'], list)
            assert isinstance(chart['supports_manual_marking'], bool)
            assert isinstance(chart['default_config'], dict)
    
    def test_get_chart_metadata(self):
        """Test getting metadata for specific chart type."""
        ChartProcessorFactory.auto_register_all(silent=True)
        
        # Get MCC metadata
        mcc_metadata = ChartProcessorFactory.get_chart_metadata('mcc')
        
        assert mcc_metadata['type'] == 'mcc'
        assert mcc_metadata['display_name'] == 'MacBeth Color Checker'
        assert 'color accuracy' in mcc_metadata['description'].lower()
        assert 'snr_y' in mcc_metadata['supported_kpis']
        assert mcc_metadata['supports_manual_marking'] is False
        assert 'debug' in mcc_metadata['default_config']
        assert 'expected_patches' in mcc_metadata['default_config']
    
    def test_get_chart_metadata_unknown_type(self):
        """Test getting metadata for unknown chart type raises error."""
        ChartProcessorFactory.auto_register_all(silent=True)
        
        with pytest.raises(ValueError, match="Unknown chart type"):
            ChartProcessorFactory.get_chart_metadata('unknown_chart')
    
    def test_create_processor_without_config(self):
        """Test creating processor without loading config file."""
        ChartProcessorFactory.auto_register_all(silent=True)
        
        # Create processor with custom settings
        processor = ChartProcessorFactory.create(
            'dynamic_range',
            output_dir=Path('output'),
            enable_manual_marking=True,
            num_patches=36,
            debug=False
        )
        
        # Verify processor was created
        assert processor is not None
        assert isinstance(processor, ChartProcessor)
        assert processor.get_chart_type() == 'dynamic_range'
        
        # Verify custom settings were applied
        assert processor.config['enable_manual_marking'] is True
        assert processor.config['num_patches'] == 36
        assert processor.config['debug'] is False
    
    def test_processor_get_chart_info(self):
        """Test processor get_chart_info method."""
        ChartProcessorFactory.auto_register_all(silent=True)
        
        processor = ChartProcessorFactory.create('mcc', output_dir=Path('output'))
        chart_info = processor.get_chart_info()
        
        # Verify chart info structure
        assert chart_info['type'] == 'mcc'
        assert chart_info['display_name'] == 'MacBeth Color Checker'
        assert isinstance(chart_info['description'], str)
        assert isinstance(chart_info['supported_kpis'], list)
        assert isinstance(chart_info['supports_manual_marking'], bool)
        assert isinstance(chart_info['default_config'], dict)
        assert isinstance(chart_info['current_config'], dict)
    
    def test_processor_get_default_config(self):
        """Test processor get_default_config method."""
        ChartProcessorFactory.auto_register_all(silent=True)
        
        # Test MCC processor
        mcc_processor = ChartProcessorFactory.create('mcc', output_dir=Path('output'))
        mcc_config = mcc_processor.get_default_config()
        assert 'debug' in mcc_config
        assert 'expected_patches' in mcc_config
        assert mcc_config['expected_patches'] == 24
        
        # Test eSFR processor
        esfr_processor = ChartProcessorFactory.create('esfr', output_dir=Path('output'))
        esfr_config = esfr_processor.get_default_config()
        assert 'debug' in esfr_config
        assert 'use_standard_positions' in esfr_config
        assert 'expected_regions' in esfr_config
        
        # Test Dynamic Range processor
        dr_processor = ChartProcessorFactory.create('dynamic_range', output_dir=Path('output'))
        dr_config = dr_processor.get_default_config()
        assert 'debug' in dr_config
        assert 'enable_manual_marking' in dr_config
        assert 'num_patches' in dr_config

