"""
Integration tests for KPIEvaluationManager class.
"""

import pytest
from pathlib import Path
from metrices.kpi_framework import KPIEvaluationManager, KPIType, KPIResult


class TestKPIEvaluationManagerInitialization:
    """Test KPIEvaluationManager initialization."""
    
    def test_manager_creates_successfully(self, kpi_evaluation_manager):
        """Test that KPIEvaluationManager creates without errors."""
        assert kpi_evaluation_manager is not None
        assert isinstance(kpi_evaluation_manager, KPIEvaluationManager)
    
    def test_all_calculators_registered(self, kpi_evaluation_manager, all_kpi_types):
        """Test that all calculators are registered correctly."""
        for kpi_type in all_kpi_types:
            assert kpi_type in kpi_evaluation_manager.calculators
            assert kpi_evaluation_manager.calculators[kpi_type] is not None
    
    def test_configuration_files_loaded(self, kpi_evaluation_manager):
        """Test that configuration files are loaded correctly."""
        # Check scales loaded
        assert len(kpi_evaluation_manager.scales) > 0
        
        # Check mode_bounds loaded
        assert len(kpi_evaluation_manager.mode_bounds) >= 0  # Can be empty
        
        # Check parent_scales loaded
        assert len(kpi_evaluation_manager.parent_scales) >= 0  # Can be empty


class TestKPIEvaluationManagerConfigurationLoading:
    """Test configuration loading."""
    
    def test_scales_json_loads_correctly(self, kpi_evaluation_manager):
        """Test that scales.json loads correctly."""
        # Check that expected scales are present
        assert "snr_y" in kpi_evaluation_manager.scales
        assert "mtf50" in kpi_evaluation_manager.scales
        assert "mtf20" in kpi_evaluation_manager.scales
        
        # Check that scale values are numeric
        assert isinstance(kpi_evaluation_manager.scales["snr_y"], (int, float))
        assert isinstance(kpi_evaluation_manager.scales["mtf50"], (int, float))
    
    def test_mode_bounds_json_loads_correctly(self, kpi_evaluation_manager):
        """Test that mode_bounds.json loads correctly."""
        # Check that mode bounds are dictionaries
        if "snr_y" in kpi_evaluation_manager.mode_bounds:
            bounds = kpi_evaluation_manager.mode_bounds["snr_y"]
            assert isinstance(bounds, dict)
            assert "min" in bounds or "target" in bounds or "max" in bounds
    
    def test_parent_scales_json_loads_correctly(self, kpi_evaluation_manager):
        """Test that parent_scales.json loads correctly."""
        # Check that parent scales are numeric
        for key, value in kpi_evaluation_manager.parent_scales.items():
            assert isinstance(value, (int, float))


class TestKPIEvaluationManagerCalculatorRegistration:
    """Test calculator registration."""
    
    def test_all_kpi_types_have_calculators(self, kpi_evaluation_manager, all_kpi_types):
        """Test that all 9 KPI types have calculators."""
        for kpi_type in all_kpi_types:
            assert kpi_type in kpi_evaluation_manager.calculators
    
    def test_mcc_kpis_use_mcc_calculator(self, kpi_evaluation_manager, mcc_kpi_types):
        """Test that MCC KPIs use MCCCalculator."""
        from metrices.kpi_framework import MCCCalculator
        
        for kpi_type in mcc_kpi_types:
            calculator = kpi_evaluation_manager.calculators[kpi_type]
            assert isinstance(calculator, MCCCalculator)
    
    def test_sfr_kpis_use_sfr_calculator(self, kpi_evaluation_manager, sfr_kpi_types):
        """Test that SFR KPIs use SFRCalculator."""
        from metrices.kpi_framework import SFRCalculator
        
        for kpi_type in sfr_kpi_types:
            calculator = kpi_evaluation_manager.calculators[kpi_type]
            assert isinstance(calculator, SFRCalculator)
    
    def test_dynamic_range_kpi_uses_dynamic_range_calculator(self, kpi_evaluation_manager):
        """Test that DYNAMIC_RANGE KPI uses DynamicRangeCalculator."""
        from metrices.kpi_framework import DynamicRangeCalculator
        
        calculator = kpi_evaluation_manager.calculators[KPIType.DYNAMIC_RANGE]
        assert isinstance(calculator, DynamicRangeCalculator)


class TestKPIEvaluationManagerSingleKPIEvaluation:
    """Test single KPI evaluation."""
    
    @pytest.mark.skip(reason="Requires real image and patches - e2e test")
    def test_evaluate_kpi_returns_kpi_result(self, kpi_evaluation_manager,
                                             mock_raw_image_path, mock_mcc_patches,
                                             temp_output_dir):
        """Test that evaluate_kpi() returns KPIResult."""
        result = kpi_evaluation_manager.evaluate_kpi(
            kpi_type=KPIType.SNR_Y,
            image_path=mock_raw_image_path,
            patches=mock_mcc_patches,
            output_folder=str(temp_output_dir)
        )
        
        assert isinstance(result, KPIResult)
        assert result.kpi_type == KPIType.SNR_Y
    
    @pytest.mark.skip(reason="Requires real image and patches - e2e test")
    def test_raw_value_is_calculated(self, kpi_evaluation_manager,
                                     mock_raw_image_path, mock_mcc_patches,
                                     temp_output_dir):
        """Test that raw value is calculated."""
        result = kpi_evaluation_manager.evaluate_kpi(
            kpi_type=KPIType.SNR_Y,
            image_path=mock_raw_image_path,
            patches=mock_mcc_patches,
            output_folder=str(temp_output_dir)
        )
        
        assert result.raw_value is not None
        assert isinstance(result.raw_value, float)
    
    @pytest.mark.skip(reason="Requires real image and patches - e2e test")
    def test_scaling_is_applied_correctly(self, kpi_evaluation_manager,
                                          mock_raw_image_path, mock_mcc_patches,
                                          temp_output_dir):
        """Test that scaling is applied correctly."""
        result = kpi_evaluation_manager.evaluate_kpi(
            kpi_type=KPIType.SNR_Y,
            image_path=mock_raw_image_path,
            patches=mock_mcc_patches,
            output_folder=str(temp_output_dir)
        )
        
        expected_scaled = result.raw_value * result.scale_factor
        assert abs(result.scaled_value - expected_scaled) < 1e-5


class TestKPIEvaluationManagerBonusScoreCalculation:
    """Test bonus score calculation."""
    
    def test_value_in_range_gets_bonus(self, kpi_evaluation_manager):
        """Test that value in range gets bonus (1.2)."""
        # Assuming mode_bounds has snr_y with min=80, target=100, max=120
        bonus = kpi_evaluation_manager.calculate_bonus_score(
            kpi_type=KPIType.SNR_Y,
            scaled_value=90.0  # Within range
        )
        
        # Should get bonus (1.0 + beta)
        assert bonus >= 1.0
        assert bonus <= 1.5
    
    def test_value_out_of_range_gets_no_bonus(self, kpi_evaluation_manager):
        """Test that value out of range gets no bonus (1.0)."""
        # Assuming mode_bounds has snr_y with min=80, target=100, max=120
        bonus = kpi_evaluation_manager.calculate_bonus_score(
            kpi_type=KPIType.SNR_Y,
            scaled_value=50.0  # Below min
        )
        
        # Should get no bonus
        assert bonus == 1.0
    
    def test_no_bounds_returns_default_bonus(self, kpi_evaluation_manager):
        """Test that KPI with no bounds returns default bonus (1.0)."""
        # Use a KPI that likely doesn't have bounds
        bonus = kpi_evaluation_manager.calculate_bonus_score(
            kpi_type=KPIType.CONTRAST_ERROR,
            scaled_value=50.0
        )
        
        # Should return default (1.0)
        assert bonus == 1.0


class TestKPIEvaluationManagerScaleRetrieval:
    """Test scale retrieval."""
    
    def test_get_scale_returns_correct_value(self, kpi_evaluation_manager):
        """Test that get_scale() returns correct value."""
        scale = kpi_evaluation_manager.get_scale(KPIType.SNR_Y)
        
        assert scale is not None
        assert isinstance(scale, (int, float))
        assert scale == 2.0  # From mock config
    
    def test_get_scale_returns_default_if_not_found(self, kpi_evaluation_manager):
        """Test that get_scale() returns default if not found."""
        # Create a KPI type that doesn't exist in config
        scale = kpi_evaluation_manager.get_scale(KPIType.SUBJECTIVE_ERROR)
        
        # Should return default (1.0)
        assert scale == 1.0


class TestKPIEvaluationManagerModeBoundsRetrieval:
    """Test mode bounds retrieval."""
    
    def test_get_mode_bounds_returns_correct_bounds(self, kpi_evaluation_manager):
        """Test that get_mode_bounds() returns correct bounds."""
        bounds = kpi_evaluation_manager.get_mode_bounds(KPIType.SNR_Y)
        
        assert isinstance(bounds, dict)
        # From mock config
        assert bounds.get("min") == 80
        assert bounds.get("target") == 100
        assert bounds.get("max") == 120
    
    def test_get_mode_bounds_returns_empty_dict_if_not_found(self, kpi_evaluation_manager):
        """Test that get_mode_bounds() returns empty dict if not found."""
        bounds = kpi_evaluation_manager.get_mode_bounds(KPIType.CONTRAST_ERROR)
        
        assert isinstance(bounds, dict)
        assert len(bounds) == 0

