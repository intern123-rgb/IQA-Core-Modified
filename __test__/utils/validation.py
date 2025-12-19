"""
Validation utilities for KPI test results.
"""

import numpy as np
from typing import Dict, Tuple, Optional, Any
from metrices import KPIType, KPIResult


# Expected KPI ranges (min, max) for validation
KPI_EXPECTED_RANGES = {
    KPIType.SNR_Y: (15.0, 60.0),  # dB
    KPIType.MTF50: (0.1, 1.0),  # cycles/pixel
    KPIType.MTF20: (0.2, 1.5),  # cycles/pixel
    KPIType.DYNAMIC_RANGE: (0.0, 2.0),  # loss value
    KPIType.MEAN_EXPOSURE_ERROR: (0.0, 30.0),  # error value
    KPIType.MEAN_WHITE_BALANCE_ERROR: (0.0, 20.0),  # error value
    KPIType.COLOR_ACCURACY_ERROR: (0.0, 15.0),  # ΔE 2000
    KPIType.MEAN_CHROMA_SATURATION_ERROR: (0.0, 15.0),  # error value
    KPIType.CONTRAST_ERROR: (0.0, 2.0),  # loss value
}


def validate_kpi_range(
    kpi_type: KPIType,
    value: float,
    custom_range: Optional[Tuple[float, float]] = None,
    tolerance: float = 0.1
) -> Tuple[bool, str]:
    """
    Validate that a KPI value falls within expected range.
    
    Args:
        kpi_type: Type of KPI
        value: KPI value to validate
        custom_range: Custom (min, max) range (overrides default)
        tolerance: Tolerance factor for range extension (0.1 = 10%)
    
    Returns:
        Tuple of (is_valid, message)
    """
    # Get expected range
    if custom_range:
        min_val, max_val = custom_range
    elif kpi_type in KPI_EXPECTED_RANGES:
        min_val, max_val = KPI_EXPECTED_RANGES[kpi_type]
    else:
        return True, f"No validation range defined for {kpi_type.value}"
    
    # Apply tolerance
    range_span = max_val - min_val
    min_val -= range_span * tolerance
    max_val += range_span * tolerance
    
    # Validate
    if np.isnan(value) or np.isinf(value):
        return False, f"{kpi_type.value} is NaN or Inf: {value}"
    
    if value < min_val or value > max_val:
        return False, f"{kpi_type.value} out of range: {value} not in [{min_val:.2f}, {max_val:.2f}]"
    
    return True, f"{kpi_type.value} in valid range: {value:.2f}"


def validate_kpi_result(
    result: KPIResult,
    check_scaling: bool = True,
    check_bonus: bool = True
) -> Tuple[bool, str]:
    """
    Validate a KPIResult object.
    
    Args:
        result: KPIResult to validate
        check_scaling: Whether to validate scaling calculations
        check_bonus: Whether to validate bonus calculations
    
    Returns:
        Tuple of (is_valid, message)
    """
    # Validate raw value range
    is_valid, msg = validate_kpi_range(result.kpi_type, result.raw_value)
    if not is_valid:
        return False, f"Raw value validation failed: {msg}"
    
    # Validate scaling calculation
    if check_scaling:
        expected_scaled = result.raw_value * result.scale_factor
        if not np.isclose(result.scaled_value, expected_scaled, rtol=1e-5):
            return False, f"Scaled value mismatch: {result.scaled_value} != {expected_scaled}"
    
    # Validate bonus calculation
    if check_bonus:
        expected_bonus_scaled = result.scaled_value * result.bonus_score
        if not np.isclose(result.bonus_scaled_value, expected_bonus_scaled, rtol=1e-5):
            return False, f"Bonus scaled value mismatch: {result.bonus_scaled_value} != {expected_bonus_scaled}"
    
    # Validate bonus score range
    if result.bonus_score < 1.0 or result.bonus_score > 1.5:
        return False, f"Bonus score out of range: {result.bonus_score} not in [1.0, 1.5]"
    
    return True, "KPIResult validation passed"


def compare_kpi_results(
    result1: KPIResult,
    result2: KPIResult,
    tolerance: float = 0.05
) -> Tuple[bool, str]:
    """
    Compare two KPIResult objects for similarity.
    
    Args:
        result1: First KPIResult
        result2: Second KPIResult
        tolerance: Relative tolerance for comparison (0.05 = 5%)
    
    Returns:
        Tuple of (is_similar, message)
    """
    if result1.kpi_type != result2.kpi_type:
        return False, f"KPI types don't match: {result1.kpi_type} != {result2.kpi_type}"
    
    # Compare raw values
    if not np.isclose(result1.raw_value, result2.raw_value, rtol=tolerance):
        return False, f"Raw values differ: {result1.raw_value} vs {result2.raw_value}"
    
    # Compare scaled values
    if not np.isclose(result1.scaled_value, result2.scaled_value, rtol=tolerance):
        return False, f"Scaled values differ: {result1.scaled_value} vs {result2.scaled_value}"
    
    return True, "KPIResults are similar"


def validate_kpi_dict(
    kpi_dict: Dict[str, float],
    expected_keys: Optional[list] = None
) -> Tuple[bool, str]:
    """
    Validate a KPI dictionary output.
    
    Args:
        kpi_dict: Dictionary of KPI results
        expected_keys: List of expected keys (optional)
    
    Returns:
        Tuple of (is_valid, message)
    """
    if not isinstance(kpi_dict, dict):
        return False, f"KPI result is not a dictionary: {type(kpi_dict)}"
    
    if len(kpi_dict) == 0:
        return False, "KPI dictionary is empty"
    
    # Check expected keys
    if expected_keys:
        missing_keys = set(expected_keys) - set(kpi_dict.keys())
        if missing_keys:
            return False, f"Missing expected keys: {missing_keys}"
    
    # Validate all values are numeric
    for key, value in kpi_dict.items():
        if not isinstance(value, (int, float)):
            return False, f"Non-numeric value for {key}: {value} ({type(value)})"
        
        if np.isnan(value) or np.isinf(value):
            return False, f"Invalid value for {key}: {value}"
    
    return True, "KPI dictionary validation passed"


def calculate_relative_error(
    actual: float,
    expected: float
) -> float:
    """
    Calculate relative error between actual and expected values.
    
    Args:
        actual: Actual value
        expected: Expected value
    
    Returns:
        Relative error as percentage
    """
    if expected == 0:
        return abs(actual) * 100
    
    return abs((actual - expected) / expected) * 100


def assert_kpi_in_range(
    kpi_type: KPIType,
    value: float,
    custom_range: Optional[Tuple[float, float]] = None
) -> None:
    """
    Assert that a KPI value is in valid range (raises AssertionError if not).
    
    Args:
        kpi_type: Type of KPI
        value: KPI value
        custom_range: Custom range (optional)
    
    Raises:
        AssertionError: If validation fails
    """
    is_valid, msg = validate_kpi_range(kpi_type, value, custom_range)
    assert is_valid, msg

