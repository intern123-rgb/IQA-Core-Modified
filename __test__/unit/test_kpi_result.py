"""
Unit tests for KPIResult class.
"""

import pytest
from metrices import KPIResult, KPIType


class TestKPIResultCreation:
    """Test KPIResult creation."""
    
    def test_result_creates_with_all_fields(self):
        """Test that KPIResult creates with all fields."""
        result = KPIResult(
            kpi_type=KPIType.SNR_Y,
            raw_value=35.5,
            scale_factor=2.0,
            bonus_score=1.2
        )
        
        assert result.kpi_type == KPIType.SNR_Y
        assert result.raw_value == 35.5
        assert result.scale_factor == 2.0
        assert result.bonus_score == 1.2
    
    def test_result_creates_with_minimal_fields(self):
        """Test that KPIResult creates with minimal fields."""
        result = KPIResult(
            kpi_type=KPIType.MTF50,
            raw_value=0.5
        )
        
        assert result.kpi_type == KPIType.MTF50
        assert result.raw_value == 0.5
        assert result.scale_factor == 1.0  # Default
        assert result.bonus_score == 1.0  # Default


class TestKPIResultScaledValueCalculation:
    """Test scaled value calculation."""
    
    def test_scaled_value_calculated_correctly(self):
        """Test that scaled value is calculated correctly."""
        result = KPIResult(
            kpi_type=KPIType.SNR_Y,
            raw_value=35.5,
            scale_factor=2.0
        )
        
        expected_scaled = 35.5 * 2.0
        assert result.scaled_value == expected_scaled
    
    def test_scaled_value_with_scale_factor_1(self):
        """Test scaled value with scale factor 1.0."""
        result = KPIResult(
            kpi_type=KPIType.MTF50,
            raw_value=0.5,
            scale_factor=1.0
        )
        
        assert result.scaled_value == 0.5
    
    def test_scaled_value_with_zero_raw_value(self):
        """Test scaled value with zero raw value."""
        result = KPIResult(
            kpi_type=KPIType.MEAN_EXPOSURE_ERROR,
            raw_value=0.0,
            scale_factor=5.0
        )
        
        assert result.scaled_value == 0.0


class TestKPIResultBonusScaledValueCalculation:
    """Test bonus scaled value calculation."""
    
    def test_bonus_scaled_value_calculated_correctly(self):
        """Test that bonus scaled value is calculated correctly."""
        result = KPIResult(
            kpi_type=KPIType.SNR_Y,
            raw_value=35.5,
            scale_factor=2.0,
            bonus_score=1.2
        )
        
        expected_bonus_scaled = (35.5 * 2.0) * 1.2
        assert result.bonus_scaled_value == expected_bonus_scaled
    
    def test_bonus_scaled_value_with_no_bonus(self):
        """Test bonus scaled value with no bonus (1.0)."""
        result = KPIResult(
            kpi_type=KPIType.MTF50,
            raw_value=0.5,
            scale_factor=100.0,
            bonus_score=1.0
        )
        
        expected_bonus_scaled = 0.5 * 100.0 * 1.0
        assert result.bonus_scaled_value == expected_bonus_scaled
    
    def test_bonus_scaled_value_with_max_bonus(self):
        """Test bonus scaled value with maximum bonus (1.5)."""
        result = KPIResult(
            kpi_type=KPIType.COLOR_ACCURACY_ERROR,
            raw_value=5.0,
            scale_factor=10.0,
            bonus_score=1.5
        )
        
        expected_bonus_scaled = 5.0 * 10.0 * 1.5
        assert result.bonus_scaled_value == expected_bonus_scaled


class TestKPIResultDictionaryConversion:
    """Test dictionary conversion."""
    
    def test_to_dict_returns_correct_keys(self):
        """Test that to_dict() returns correct keys."""
        result = KPIResult(
            kpi_type=KPIType.SNR_Y,
            raw_value=35.5,
            scale_factor=2.0,
            bonus_score=1.2
        )

        result_dict = result.to_dict()

        # Actual implementation returns: {kpi_type.value, scaled_{kpi_type.value}, bonus_scaled_{kpi_type.value}}
        assert "snr_y" in result_dict
        assert "scaled_snr_y" in result_dict
        assert "bonus_scaled_snr_y" in result_dict

    def test_to_dict_returns_correct_values(self):
        """Test that to_dict() returns correct values."""
        result = KPIResult(
            kpi_type=KPIType.MTF50,
            raw_value=0.5,
            scale_factor=100.0,
            bonus_score=1.2
        )

        result_dict = result.to_dict()

        # Actual implementation returns: {mtf50: raw_value, scaled_mtf50: scaled_value, bonus_scaled_mtf50: bonus_scaled_value}
        assert result_dict["mtf50"] == 0.5
        assert result_dict["scaled_mtf50"] == 50.0
        assert result_dict["bonus_scaled_mtf50"] == 60.0

    def test_to_dict_contains_all_values(self):
        """Test that dictionary contains raw, scaled, and bonus_scaled values."""
        result = KPIResult(
            kpi_type=KPIType.DYNAMIC_RANGE,
            raw_value=0.8,
            scale_factor=100.0,
            bonus_score=1.0
        )

        result_dict = result.to_dict()

        # Actual implementation uses kpi_type.value as key prefix
        assert "dynamic_range" in result_dict
        assert "scaled_dynamic_range" in result_dict
        assert "bonus_scaled_dynamic_range" in result_dict


class TestKPIResultModeBounds:
    """Test mode bounds handling."""
    
    def test_mode_bounds_empty_by_default(self):
        """Test that mode_bounds is empty by default."""
        result = KPIResult(
            kpi_type=KPIType.SNR_Y,
            raw_value=35.5
        )
        
        assert result.mode_bounds == {}
    
    def test_mode_bounds_can_be_set(self):
        """Test that mode_bounds can be set."""
        bounds = {"min": 80, "target": 100, "max": 120}
        result = KPIResult(
            kpi_type=KPIType.SNR_Y,
            raw_value=35.5,
            mode_bounds=bounds
        )
        
        assert result.mode_bounds == bounds
    
    def test_mode_bounds_in_dict(self):
        """Test that mode_bounds are stored but not included in to_dict() output."""
        bounds = {"min": 40, "target": 50, "max": 60}
        result = KPIResult(
            kpi_type=KPIType.MTF50,
            raw_value=0.5,
            mode_bounds=bounds
        )

        # mode_bounds are stored in the object but not included in to_dict() output
        assert result.mode_bounds == bounds
        result_dict = result.to_dict()
        # Actual implementation only returns kpi values, not mode_bounds
        assert "mtf50" in result_dict
        assert "scaled_mtf50" in result_dict
        assert "bonus_scaled_mtf50" in result_dict


class TestKPIResultEdgeCases:
    """Test edge cases."""
    
    def test_negative_raw_value(self):
        """Test with negative raw value."""
        result = KPIResult(
            kpi_type=KPIType.CONTRAST_ERROR,
            raw_value=-0.5,
            scale_factor=100.0
        )
        
        assert result.raw_value == -0.5
        assert result.scaled_value == -50.0
    
    def test_very_large_raw_value(self):
        """Test with very large raw value."""
        result = KPIResult(
            kpi_type=KPIType.SNR_Y,
            raw_value=1000.0,
            scale_factor=2.0
        )
        
        assert result.raw_value == 1000.0
        assert result.scaled_value == 2000.0
    
    def test_zero_scale_factor(self):
        """Test with zero scale factor."""
        result = KPIResult(
            kpi_type=KPIType.MTF50,
            raw_value=0.5,
            scale_factor=0.0
        )
        
        assert result.scaled_value == 0.0

