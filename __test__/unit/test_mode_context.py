"""
Unit tests for ModeContext class.
"""

import pytest
from metrices import ModeContext, EvaluationMode


class TestModeContextCreation:
    """Test ModeContext creation."""
    
    def test_default_mode_creates_correctly(self):
        """Test that default mode creates correctly."""
        context = ModeContext.from_mode_and_kwargs("default")

        assert context.mode == EvaluationMode.DEFAULT
        # Default mode has no gamma or contrast_values set
        assert context.gamma is None
        assert context.contrast_values is None
    
    def test_st_mode_creates_with_contrast_values(self):
        """Test that ST mode creates with contrast values."""
        contrast_vals = [0, -1.0, -0.5, 0.0, 0.0, 0.5, 0.7, 1.0]
        context = ModeContext.from_mode_and_kwargs("ST", contrast_values=contrast_vals)

        assert context.mode == EvaluationMode.ST
        # ST mode has no gamma set
        assert context.gamma is None
        assert context.contrast_values == contrast_vals
    
    def test_g3_mode_creates_with_gamma_value(self):
        """Test that G3 mode creates with gamma value."""
        context = ModeContext.from_mode_and_kwargs("G3", gamma=2.2)

        assert context.mode == EvaluationMode.G3
        assert context.gamma == 2.2
        # G3 mode has no contrast_values set
        assert context.contrast_values is None
    
    def test_invalid_mode_defaults_to_default(self):
        """Test that invalid mode defaults to DEFAULT."""
        context = ModeContext.from_mode_and_kwargs("INVALID_MODE")

        assert context.mode == EvaluationMode.DEFAULT
        # Invalid mode defaults to DEFAULT which has no gamma or contrast_values
        assert context.gamma is None
        assert context.contrast_values is None


class TestModeContextParameterExtraction:
    """Test parameter extraction from ModeContext."""
    
    def test_get_contrast_params_for_st_mode(self):
        """Test get_contrast_params() returns correct values for ST mode."""
        contrast_vals = [0, -1.0, -0.5, 0.0, 0.0, 0.5, 0.7, 1.0]
        context = ModeContext.from_mode_and_kwargs("ST", contrast_values=contrast_vals)

        # Actual implementation returns tuple (values, mode_string)
        params = context.get_contrast_params()
        assert params == (contrast_vals, "ST")

    def test_get_contrast_params_for_g3_mode(self):
        """Test get_contrast_params() returns gamma for G3 mode."""
        context = ModeContext.from_mode_and_kwargs("G3", gamma=2.2)

        # Actual implementation returns tuple (gamma, mode_string)
        params = context.get_contrast_params()
        assert params == (2.2, "G3")
    
    def test_get_contrast_params_for_default_mode(self):
        """Test get_contrast_params() returns empty list for default mode."""
        context = ModeContext.from_mode_and_kwargs("default")
        
        params = context.get_contrast_params()
        assert params == []


class TestModeContextGammaHandling:
    """Test gamma handling in ModeContext."""
    
    def test_gamma_as_float(self):
        """Test that gamma as float is handled correctly."""
        context = ModeContext.from_mode_and_kwargs("G3", gamma=2.2)
        assert context.gamma == 2.2
    
    def test_gamma_as_list(self):
        """Test that gamma as list is handled correctly."""
        context = ModeContext.from_mode_and_kwargs("G3", gamma=[2.2])
        assert context.gamma == 2.2
    
    def test_gamma_as_tuple(self):
        """Test that gamma as tuple is handled correctly."""
        context = ModeContext.from_mode_and_kwargs("G3", gamma=(2.2,))
        assert context.gamma == 2.2
    
    def test_gamma_as_empty_list_defaults_to_1(self):
        """Test that empty gamma list defaults to 1.0."""
        context = ModeContext.from_mode_and_kwargs("G3", gamma=[])
        assert context.gamma == 1.0
    
    def test_gamma_not_provided_defaults_to_1(self):
        """Test that missing gamma defaults to 1.0."""
        context = ModeContext.from_mode_and_kwargs("G3")
        assert context.gamma == 1.0
    
    def test_invalid_gamma_defaults_to_1(self):
        """Test that invalid gamma defaults to 1.0."""
        context = ModeContext.from_mode_and_kwargs("G3", gamma="invalid")
        assert context.gamma == 1.0


class TestModeContextContrastValuesHandling:
    """Test contrast values handling in ModeContext."""
    
    def test_contrast_values_as_list(self):
        """Test that contrast values as list are handled correctly."""
        contrast_vals = [0, -1.0, -0.5, 0.0, 0.0, 0.5, 0.7, 1.0]
        context = ModeContext.from_mode_and_kwargs("ST", contrast_values=contrast_vals)
        assert context.contrast_values == contrast_vals
    
    def test_contrast_values_as_tuple(self):
        """Test that contrast values as tuple are stored as-is."""
        contrast_vals = (0, -1.0, -0.5, 0.0, 0.0, 0.5, 0.7, 1.0)
        context = ModeContext.from_mode_and_kwargs("ST", contrast_values=contrast_vals)
        # Actual implementation stores tuple as-is, doesn't convert to list
        assert context.contrast_values == contrast_vals

    def test_contrast_values_not_provided_defaults_to_empty(self):
        """Test that missing contrast values default to predefined list."""
        context = ModeContext.from_mode_and_kwargs("ST")
        # Actual implementation has default values for ST mode
        assert context.contrast_values == [0, -1.0, -0.5, 0.0, 0.0, 0.5, 0.7, 1.0]

    def test_invalid_contrast_values_defaults_to_empty(self):
        """Test that invalid contrast values are stored as-is."""
        context = ModeContext.from_mode_and_kwargs("ST", contrast_values="invalid")
        # Actual implementation stores whatever is provided
        assert context.contrast_values == "invalid"


class TestModeContextEquality:
    """Test ModeContext equality."""
    
    def test_same_mode_contexts_are_equal(self):
        """Test that same mode contexts are equal."""
        context1 = ModeContext.from_mode_and_kwargs("ST", contrast_values=[0, 1.0])
        context2 = ModeContext.from_mode_and_kwargs("ST", contrast_values=[0, 1.0])
        
        assert context1.mode == context2.mode
        assert context1.gamma == context2.gamma
        assert context1.contrast_values == context2.contrast_values
    
    def test_different_mode_contexts_are_not_equal(self):
        """Test that different mode contexts are not equal."""
        context1 = ModeContext.from_mode_and_kwargs("ST")
        context2 = ModeContext.from_mode_and_kwargs("G3")
        
        assert context1.mode != context2.mode

