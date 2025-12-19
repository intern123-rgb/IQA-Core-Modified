"""
End-to-end tests using real test charts from charts/ folder.
"""

import pytest
from pathlib import Path
import cv2
import numpy as np

from metrices.kpi_framework import KPIType, KPIEvaluationManager
from __test__.utils.validation import validate_kpi_range


class TestMCCChartProcessing:
    """Test KPI calculations using real MacBeth Color Checker chart."""
    
    def test_mcc_chart_exists(self, mcc_chart_path):
        """Test that MCC chart file exists."""
        assert mcc_chart_path is not None, "MCC chart not found in charts/ folder"
        assert Path(mcc_chart_path).exists(), f"MCC chart file does not exist: {mcc_chart_path}"
    
    def test_mcc_chart_loads(self, mcc_chart_path):
        """Test that MCC chart can be loaded."""
        if mcc_chart_path is None:
            pytest.skip("MCC chart not available")
        
        image = cv2.imread(mcc_chart_path)
        assert image is not None, f"Failed to load MCC chart: {mcc_chart_path}"
        assert len(image.shape) == 3, "MCC chart should be color image"
        assert image.shape[2] == 3, "MCC chart should have 3 channels"
    
    def test_mcc_chart_dimensions(self, mcc_chart_path):
        """Test MCC chart has reasonable dimensions."""
        if mcc_chart_path is None:
            pytest.skip("MCC chart not available")
        
        image = cv2.imread(mcc_chart_path)
        height, width = image.shape[:2]
        
        # Chart should be reasonably sized
        assert width > 100, f"Chart width too small: {width}"
        assert height > 100, f"Chart height too small: {height}"
        assert width < 10000, f"Chart width too large: {width}"
        assert height < 10000, f"Chart height too large: {height}"


class TesteSFRChartProcessing:
    """Test KPI calculations using real eSFR chart."""
    
    def test_esfr_chart_exists(self, esfr_chart_path):
        """Test that eSFR chart file exists."""
        assert esfr_chart_path is not None, "eSFR chart not found in charts/ folder"
        assert Path(esfr_chart_path).exists(), f"eSFR chart file does not exist: {esfr_chart_path}"
    
    def test_esfr_chart_loads(self, esfr_chart_path):
        """Test that eSFR chart can be loaded."""
        if esfr_chart_path is None:
            pytest.skip("eSFR chart not available")
        
        image = cv2.imread(esfr_chart_path)
        assert image is not None, f"Failed to load eSFR chart: {esfr_chart_path}"
    
    def test_esfr_chart_has_edges(self, esfr_chart_path):
        """Test that eSFR chart contains slanted edges."""
        if esfr_chart_path is None:
            pytest.skip("eSFR chart not available")
        
        image = cv2.imread(esfr_chart_path, cv2.IMREAD_GRAYSCALE)
        
        # Detect edges using Canny
        edges = cv2.Canny(image, 50, 150)
        edge_pixels = np.sum(edges > 0)
        
        # Should have significant edge content
        total_pixels = image.shape[0] * image.shape[1]
        edge_ratio = edge_pixels / total_pixels
        
        assert edge_ratio > 0.01, f"eSFR chart should have edges, found {edge_ratio:.2%}"


class TestDynamicRangeChartProcessing:
    """Test KPI calculations using real dynamic range chart."""
    
    def test_dynamic_range_chart_exists(self, dynamic_range_chart_path):
        """Test that dynamic range chart file exists."""
        assert dynamic_range_chart_path is not None, "Dynamic range chart not found in charts/ folder"
        assert Path(dynamic_range_chart_path).exists(), f"Dynamic range chart does not exist: {dynamic_range_chart_path}"
    
    def test_dynamic_range_chart_loads(self, dynamic_range_chart_path):
        """Test that dynamic range chart can be loaded."""
        if dynamic_range_chart_path is None:
            pytest.skip("Dynamic range chart not available")
        
        image = cv2.imread(dynamic_range_chart_path)
        assert image is not None, f"Failed to load dynamic range chart: {dynamic_range_chart_path}"
    
    def test_dynamic_range_chart_has_patches(self, dynamic_range_chart_path):
        """Test that dynamic range chart has varying intensity patches."""
        if dynamic_range_chart_path is None:
            pytest.skip("Dynamic range chart not available")
        
        image = cv2.imread(dynamic_range_chart_path, cv2.IMREAD_GRAYSCALE)
        
        # Check that image has good dynamic range
        min_val = np.min(image)
        max_val = np.max(image)
        dynamic_range = max_val - min_val
        
        assert dynamic_range > 50, f"Chart should have good dynamic range, found {dynamic_range}"


class TestCheckerboardChartProcessing:
    """Test checkerboard chart for texture and distortion analysis."""
    
    def test_checkerboard_chart_exists(self, checkerboard_chart_path):
        """Test that checkerboard chart file exists."""
        if checkerboard_chart_path is None:
            pytest.skip("Checkerboard chart not available")
        
        assert Path(checkerboard_chart_path).exists(), f"Checkerboard chart does not exist: {checkerboard_chart_path}"
    
    def test_checkerboard_chart_loads(self, checkerboard_chart_path):
        """Test that checkerboard chart can be loaded."""
        if checkerboard_chart_path is None:
            pytest.skip("Checkerboard chart not available")
        
        image = cv2.imread(checkerboard_chart_path)
        assert image is not None, f"Failed to load checkerboard chart: {checkerboard_chart_path}"
    
    def test_checkerboard_has_pattern(self, checkerboard_chart_path):
        """Test that checkerboard has alternating pattern."""
        if checkerboard_chart_path is None:
            pytest.skip("Checkerboard chart not available")
        
        image = cv2.imread(checkerboard_chart_path, cv2.IMREAD_GRAYSCALE)
        
        # Check for high frequency content (checkerboard pattern)
        # Use FFT to detect periodic pattern
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        # Should have significant high-frequency content
        center_y, center_x = magnitude.shape[0] // 2, magnitude.shape[1] // 2
        center_region = magnitude[center_y-10:center_y+10, center_x-10:center_x+10]
        outer_region = magnitude.copy()
        outer_region[center_y-10:center_y+10, center_x-10:center_x+10] = 0
        
        high_freq_energy = np.sum(outer_region)
        total_energy = np.sum(magnitude)
        
        assert high_freq_energy / total_energy > 0.1, "Checkerboard should have high-frequency content"


class TestAllChartsAvailability:
    """Test that all required charts are available."""
    
    def test_all_charts_dictionary(self, all_chart_paths):
        """Test that all_chart_paths fixture returns dictionary."""
        assert isinstance(all_chart_paths, dict)
        assert "mcc" in all_chart_paths
        assert "esfr" in all_chart_paths
        assert "dynamic_range" in all_chart_paths
    
    def test_at_least_one_chart_available(self, all_chart_paths):
        """Test that at least one chart is available."""
        available_charts = [name for name, path in all_chart_paths.items() if path is not None]
        assert len(available_charts) > 0, "At least one chart should be available in charts/ folder"
    
    def test_list_available_charts(self, all_chart_paths):
        """List all available charts for debugging."""
        print("\n=== Available Charts ===")
        for name, path in all_chart_paths.items():
            if path is not None:
                print(f"✓ {name}: {Path(path).name}")
            else:
                print(f"✗ {name}: Not found")

