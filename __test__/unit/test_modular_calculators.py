"""
Unit tests for modular metric calculators.

Tests the new modular calculator architecture where each metric
has its own calculator class.
"""

import pytest
import numpy as np
from pathlib import Path

from metrices import (
    KPIType,
    MetricCalculator,
    SNRCalculator,
    MTFCalculator,
    DynamicRangeCalculator,
    ExposureErrorCalculator,
    WhiteBalanceErrorCalculator,
    ColorAccuracyCalculator,
    ChromaSaturationCalculator,
    ContrastCalculator,
)


class TestMetricCalculatorInterface:
    """Test the MetricCalculator abstract base class interface."""

    def test_all_calculators_implement_interface(self):
        """Test that all calculators implement MetricCalculator interface."""
        calculators = [
            SNRCalculator,
            MTFCalculator,
            DynamicRangeCalculator,
            ExposureErrorCalculator,
            WhiteBalanceErrorCalculator,
            ColorAccuracyCalculator,
            ChromaSaturationCalculator,
            ContrastCalculator,
        ]

        for calc_class in calculators:
            assert issubclass(calc_class, MetricCalculator), \
                f"{calc_class.__name__} must inherit from MetricCalculator"

    def test_calculators_have_required_methods(self):
        """Test that all calculators have required methods."""
        required_methods = ['get_metric_type', 'calculate', 'is_chart_agnostic',
                           'requires_reference_data']

        # Test with SNRCalculator as example
        calc = SNRCalculator()
        for method in required_methods:
            assert hasattr(calc, method), \
                f"Calculator must have {method} method"


class TestSNRCalculator:
    """Test SNRCalculator (chart-agnostic)."""

    def test_initialization_without_mcc_data(self):
        """Test SNRCalculator can be created without MCC data."""
        calc = SNRCalculator()
        assert calc is not None
        assert calc.mcc_data is None

    def test_initialization_with_mcc_data(self, workspace_root):
        """Test SNRCalculator can be created with MCC data."""
        mcc_data_path = workspace_root / "data" / "custom_mcc.json"
        if mcc_data_path.exists():
            calc = SNRCalculator(mcc_data_path=str(mcc_data_path))
            assert calc.mcc_data is not None

    def test_get_metric_type(self):
        """Test get_metric_type returns correct KPI type."""
        calc = SNRCalculator()
        assert calc.get_metric_type() == KPIType.SNR_Y

    def test_is_chart_agnostic(self):
        """Test SNR is chart-agnostic."""
        calc = SNRCalculator()
        assert calc.is_chart_agnostic() is True

    def test_requires_reference_data(self):
        """Test SNR doesn't require reference data."""
        calc = SNRCalculator()
        assert calc.requires_reference_data() is False


class TestMTFCalculator:
    """Test MTFCalculator (eSFR-specific)."""

    def test_initialization(self):
        """Test MTFCalculator creates successfully."""
        calc = MTFCalculator()
        assert calc is not None
        assert hasattr(calc, 'supported_metrics')

    def test_get_metric_type(self):
        """Test get_metric_type returns MTF50 by default."""
        calc = MTFCalculator()
        assert calc.get_metric_type() == KPIType.MTF50

    def test_is_chart_agnostic(self):
        """Test MTF is eSFR-specific."""
        calc = MTFCalculator()
        assert calc.is_chart_agnostic() is False

    def test_supports_both_mtf_metrics(self):
        """Test MTF calculator supports both MTF50 and MTF20."""
        calc = MTFCalculator()
        assert KPIType.MTF50 in calc.supported_metrics
        assert KPIType.MTF20 in calc.supported_metrics


class TestDynamicRangeCalculator:
    """Test DynamicRangeCalculator."""

    def test_initialization(self):
        """Test DynamicRangeCalculator creates successfully."""
        calc = DynamicRangeCalculator()
        assert calc is not None

    def test_get_metric_type(self):
        """Test get_metric_type returns correct type."""
        calc = DynamicRangeCalculator()
        assert calc.get_metric_type() == KPIType.DYNAMIC_RANGE

    def test_is_chart_agnostic(self):
        """Test Dynamic Range is chart-specific."""
        calc = DynamicRangeCalculator()
        assert calc.is_chart_agnostic() is False


class TestMCCSpecificCalculators:
    """Test MCC-specific calculators."""

    def test_exposure_calculator_requires_mcc_data(self, workspace_root):
        """Test ExposureErrorCalculator requires MCC data."""
        mcc_data_path = workspace_root / "data" / "custom_mcc.json"

        if mcc_data_path.exists():
            calc = ExposureErrorCalculator(mcc_data_path=str(mcc_data_path))
            assert calc.mcc_data is not None
            assert calc.is_chart_agnostic() is False
            assert calc.requires_reference_data() is True

    def test_white_balance_calculator(self, workspace_root):
        """Test WhiteBalanceErrorCalculator."""
        mcc_data_path = workspace_root / "data" / "custom_mcc.json"

        if mcc_data_path.exists():
            calc = WhiteBalanceErrorCalculator(mcc_data_path=str(mcc_data_path))
            assert calc.get_metric_type() == KPIType.MEAN_WHITE_BALANCE_ERROR


class TestDynamicRangeCalculatorEnhanced:
    """Test enhanced DynamicRangeCalculator with Imatest-aligned metrics."""

    @pytest.fixture
    def calculator(self):
        return DynamicRangeCalculator()

    @pytest.fixture
    def mock_patches(self):
        """Create mock patches for testing."""
        patches = []
        for i in range(36):
            patches.append({
                'coordinates': {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
            })
        return patches

    @pytest.fixture
    def mock_image(self):
        """Create a mock gradient image."""
        # Create a gradient image (high to low intensity)
        # 36 patches, 10x10 pixels each
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        return img

    def test_quality_based_dr_structure(self, calculator, mock_image, mock_patches):
        """Test quality-based DR calculation returns correct structure."""
        # Mock internal calculation to avoid complex image creation
        # We'll use a subclass or mock for stricter testing, but here we test structure

        # Create a synthetic result that calculate() would produce
        result = calculator.calculate(mock_image, mock_patches, is_iq_analysis=True)

        assert 'quality_based_dr' in result
        qdr = result['quality_based_dr']
        assert 'high_20db' in qdr
        assert 'med_high_12db' in qdr
        assert 'medium_6db' in qdr
        assert 'low_0db' in qdr

    def test_gamma_calculation_structure(self, calculator, mock_image, mock_patches):
        """Test gamma calculation returns correct structure."""
        result = calculator.calculate(mock_image, mock_patches, is_iq_analysis=True)

        assert 'gamma' in result
        assert 'gamma_reciprocal' in result
        assert 'gamma_r_squared' in result

    def test_per_channel_analysis(self, calculator, mock_image, mock_patches):
        """Test per-channel analysis returns correct structure."""
        result = calculator.calculate(mock_image, mock_patches, is_iq_analysis=True)

        assert 'channel_analysis' in result
        channels = ['red', 'green', 'blue', 'luminance']
        for ch in channels:
            assert ch in result['channel_analysis']
            assert 'dynamic_range_stops' in result['channel_analysis'][ch]
            assert 'mean_snr' in result['channel_analysis'][ch]

    def test_slope_based_dr_structure(self, calculator, mock_image, mock_patches):
        """Test slope-based DR returns correct structure."""
        result = calculator.calculate(mock_image, mock_patches, is_iq_analysis=True)

        assert 'slope_based_dr' in result
        assert 'stops' in result['slope_based_dr']
        assert 'max_slope' in result['slope_based_dr']
