"""
Unit tests for chart processor calculator composition.

Tests that chart processors correctly compose multiple metric calculators
instead of using monolithic calculators.
"""

import pytest
from pathlib import Path

from chart_processors import ChartProcessorFactory
from metrices import KPIType, MetricCalculator


class TestMCCProcessorComposition:
    """Test MCC processor uses calculator composition."""
    
    def test_mcc_processor_has_calculators_dict(self, temp_output_dir):
        """Test MCC processor has calculators dictionary."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('mcc', output_dir=temp_output_dir)
        
        assert hasattr(processor, 'calculators')
        assert isinstance(processor.calculators, dict)
    
    def test_mcc_processor_has_correct_calculators(self, temp_output_dir):
        """Test MCC processor has all expected calculators."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('mcc', output_dir=temp_output_dir)
        
        expected_kpis = [
            KPIType.SNR_Y,
            KPIType.MEAN_EXPOSURE_ERROR,
            KPIType.MEAN_WHITE_BALANCE_ERROR,
            KPIType.COLOR_ACCURACY_ERROR,
            KPIType.MEAN_CHROMA_SATURATION_ERROR,
        ]
        
        for kpi_type in expected_kpis:
            assert kpi_type in processor.calculators, \
                f"MCC processor should have calculator for {kpi_type.value}"
    
    def test_mcc_calculators_are_metric_calculators(self, temp_output_dir):
        """Test all MCC calculators implement MetricCalculator interface."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('mcc', output_dir=temp_output_dir)
        
        for kpi_type, calculator in processor.calculators.items():
            assert isinstance(calculator, MetricCalculator), \
                f"Calculator for {kpi_type.value} must be a MetricCalculator instance"
    
    def test_get_supported_kpis_returns_calculator_keys(self, temp_output_dir):
        """Test get_supported_kpis returns keys from calculators dict."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('mcc', output_dir=temp_output_dir)
        
        supported_kpis = processor.get_supported_kpis()
        calculator_keys = list(processor.calculators.keys())
        
        assert supported_kpis == calculator_keys


class TesteSFRProcessorComposition:
    """Test eSFR processor uses calculator composition."""
    
    def test_esfr_processor_has_calculators_dict(self, temp_output_dir):
        """Test eSFR processor has calculators dictionary."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('esfr', output_dir=temp_output_dir)
        
        assert hasattr(processor, 'calculators')
        assert isinstance(processor.calculators, dict)
    
    def test_esfr_processor_has_mtf_calculators(self, temp_output_dir):
        """Test eSFR processor has MTF50 and MTF20 calculators."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('esfr', output_dir=temp_output_dir)
        
        assert KPIType.MTF50 in processor.calculators
        assert KPIType.MTF20 in processor.calculators
    
    def test_esfr_uses_same_mtf_calculator_instance(self, temp_output_dir):
        """Test eSFR uses same MTFCalculator instance for both MTF50 and MTF20."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('esfr', output_dir=temp_output_dir)
        
        mtf50_calc = processor.calculators[KPIType.MTF50]
        mtf20_calc = processor.calculators[KPIType.MTF20]
        
        # Should be the same instance
        assert mtf50_calc is mtf20_calc


class TestDynamicRangeProcessorComposition:
    """Test Dynamic Range processor uses calculator composition."""
    
    def test_dr_processor_has_calculators_dict(self, temp_output_dir):
        """Test DR processor has calculators dictionary."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('dynamic_range', output_dir=temp_output_dir)
        
        assert hasattr(processor, 'calculators')
        assert isinstance(processor.calculators, dict)
    
    def test_dr_processor_has_dynamic_range_calculator(self, temp_output_dir):
        """Test DR processor has dynamic range calculator."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('dynamic_range', output_dir=temp_output_dir)
        
        assert KPIType.DYNAMIC_RANGE in processor.calculators
    
    def test_dr_calculator_is_metric_calculator(self, temp_output_dir):
        """Test DR calculator implements MetricCalculator interface."""
        ChartProcessorFactory.initialize()
        processor = ChartProcessorFactory.create('dynamic_range', output_dir=temp_output_dir)
        
        dr_calc = processor.calculators[KPIType.DYNAMIC_RANGE]
        assert isinstance(dr_calc, MetricCalculator)


class TestCalculatorReusability:
    """Test calculator reusability across chart types."""
    
    def test_snr_calculator_is_chart_agnostic(self, temp_output_dir):
        """Test SNR calculator can be used with any chart type."""
        ChartProcessorFactory.initialize()
        mcc_processor = ChartProcessorFactory.create('mcc', output_dir=temp_output_dir)
        
        snr_calc = mcc_processor.calculators[KPIType.SNR_Y]
        assert snr_calc.is_chart_agnostic() is True
    
    def test_mcc_specific_calculators_not_chart_agnostic(self, temp_output_dir):
        """Test MCC-specific calculators are not chart-agnostic."""
        ChartProcessorFactory.initialize()
        mcc_processor = ChartProcessorFactory.create('mcc', output_dir=temp_output_dir)
        
        exposure_calc = mcc_processor.calculators[KPIType.MEAN_EXPOSURE_ERROR]
        assert exposure_calc.is_chart_agnostic() is False
        assert exposure_calc.requires_reference_data() is True

