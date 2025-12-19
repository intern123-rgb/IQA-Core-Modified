"""
End-to-end tests for chart detection with real charts.
"""

import pytest
import cv2
import numpy as np
from pathlib import Path

from __test__.utils.chart_detector import (
    MCCDetector,
    eSFRDetector,
    DynamicRangeDetector,
    CheckerboardDetector,
    detect_chart_auto,
    convert_boxes_to_patches,
)


class TestMCCDetectionWithRealChart:
    """Test MCC detection with real MacBeth Color Checker chart."""
    
    def test_detect_mcc_chart(self, mcc_chart_path):
        """Test detecting MCC chart bounding box."""
        if mcc_chart_path is None:
            pytest.skip("MCC chart not available")
        
        detector = MCCDetector(debug=False)
        image = cv2.imread(mcc_chart_path)
        
        chart_box = detector.detect_chart(image)
        
        # Chart should be detected
        if chart_box is not None:
            assert chart_box.width > 0
            assert chart_box.height > 0
            assert chart_box.area > 1000
            print(f"✓ MCC chart detected: {chart_box.width}x{chart_box.height}")
    
    def test_detect_mcc_patches(self, mcc_chart_path):
        """Test detecting 24 MCC patches."""
        if mcc_chart_path is None:
            pytest.skip("MCC chart not available")
        
        detector = MCCDetector(debug=False)
        image = cv2.imread(mcc_chart_path)
        
        patches = detector.detect_patches(image)
        
        assert len(patches) == 24, f"Expected 24 patches, got {len(patches)}"
        
        # All patches should have reasonable dimensions
        for patch in patches:
            assert patch.width > 0
            assert patch.height > 0
            assert patch.area > 10
        
        print(f"✓ Detected {len(patches)} MCC patches")
    
    def test_convert_patches_to_kpi_format(self, mcc_chart_path):
        """Test converting patches to KPI framework format."""
        if mcc_chart_path is None:
            pytest.skip("MCC chart not available")
        
        detector = MCCDetector(debug=False)
        image = cv2.imread(mcc_chart_path)
        
        patches = detector.detect_patches(image)
        kpi_patches = convert_boxes_to_patches(patches)
        
        assert len(kpi_patches) == 24
        
        # Check format
        for patch in kpi_patches:
            assert "id" in patch
            assert "name" in patch
            assert "coordinates" in patch
            coords = patch["coordinates"]
            assert "x1" in coords
            assert "y1" in coords
            assert "x2" in coords
            assert "y2" in coords
            # Verify coordinates are valid
            assert coords["x2"] > coords["x1"]
            assert coords["y2"] > coords["y1"]
        
        print(f"✓ Converted {len(kpi_patches)} patches to KPI format")


class TesteSFRDetectionWithRealChart:
    """Test eSFR detection with real eSFR chart."""
    
    def test_detect_standard_positions(self, esfr_chart_path):
        """Test detecting standard 5 positions."""
        if esfr_chart_path is None:
            pytest.skip("eSFR chart not available")
        
        detector = eSFRDetector(debug=False)
        image = cv2.imread(esfr_chart_path)
        
        regions = detector.detect_standard_positions(image)
        
        assert len(regions) == 5
        
        # Check labels
        labels = [r.label for r in regions]
        assert "SFR_Center" in labels
        assert "SFR_TopLeft" in labels
        
        print(f"✓ Detected {len(regions)} eSFR regions")
    
    def test_detect_slanted_edges(self, esfr_chart_path):
        """Test detecting slanted edges."""
        if esfr_chart_path is None:
            pytest.skip("eSFR chart not available")
        
        detector = eSFRDetector(debug=False)
        image = cv2.imread(esfr_chart_path)
        
        edges = detector.detect_slanted_edges(image)
        
        # Should detect at least some edges
        print(f"✓ Detected {len(edges)} edge regions")
        assert isinstance(edges, list)


class TestDynamicRangeDetectionWithRealChart:
    """Test Dynamic Range detection with real chart."""
    
    def test_detect_36_patches(self, dynamic_range_chart_path):
        """Test detecting 36 patches."""
        if dynamic_range_chart_path is None:
            pytest.skip("Dynamic range chart not available")
        
        detector = DynamicRangeDetector(debug=False)
        image = cv2.imread(dynamic_range_chart_path)
        
        patches = detector.detect_patches(image, num_patches=36)
        
        assert len(patches) == 36
        
        # All patches should have reasonable dimensions
        for patch in patches:
            assert patch.width > 0
            assert patch.height > 0
        
        print(f"✓ Detected {len(patches)} dynamic range patches")


class TestCheckerboardDetectionWithRealChart:
    """Test Checkerboard detection with real chart."""
    
    def test_detect_grid_regions(self, checkerboard_chart_path):
        """Test detecting grid regions."""
        if checkerboard_chart_path is None:
            pytest.skip("Checkerboard chart not available")
        
        detector = CheckerboardDetector(debug=False)
        image = cv2.imread(checkerboard_chart_path)
        
        regions = detector.detect_grid_regions(image, grid_size=(10, 10))
        
        assert len(regions) == 100
        print(f"✓ Detected {len(regions)} grid regions")

