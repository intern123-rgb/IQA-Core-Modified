"""
Unit tests for chart detection utilities.
"""

import pytest
import cv2
import numpy as np
from pathlib import Path

from __test__.utils.chart_detector import (
    BoundingBox,
    MCCDetector,
    eSFRDetector,
    DynamicRangeDetector,
    CheckerboardDetector,
    convert_boxes_to_patches,
    filter_boxes_by_area,
    sort_boxes_grid,
    auto_detect_chart_type,
    detect_chart_auto,
)


class TestBoundingBox:
    """Test BoundingBox dataclass."""
    
    def test_bounding_box_creation(self):
        """Test creating a bounding box."""
        box = BoundingBox(x=10, y=20, width=100, height=50)
        
        assert box.x == 10
        assert box.y == 20
        assert box.width == 100
        assert box.height == 50
    
    def test_bounding_box_properties(self):
        """Test bounding box computed properties."""
        box = BoundingBox(x=10, y=20, width=100, height=50)
        
        assert box.x2 == 110
        assert box.y2 == 70
        assert box.center == (60, 45)
        assert box.area == 5000
    
    def test_to_dict(self):
        """Test converting bounding box to dictionary."""
        box = BoundingBox(x=10, y=20, width=100, height=50, confidence=0.95, label="Test")
        result = box.to_dict()
        
        assert result["x"] == 10
        assert result["y"] == 20
        assert result["width"] == 100
        assert result["height"] == 50
        assert result["confidence"] == 0.95
        assert result["label"] == "Test"
    
    def test_to_patch_format(self):
        """Test converting to patch format."""
        box = BoundingBox(x=10, y=20, width=100, height=50, label="Patch_01")
        patch = box.to_patch_format()

        assert patch["id"] == "Patch_01"
        assert patch["name"] == "Patch_01"
        assert "coordinates" in patch
        assert patch["coordinates"]["x1"] == 10
        assert patch["coordinates"]["y1"] == 20
        assert patch["coordinates"]["x2"] == 110  # x + width
        assert patch["coordinates"]["y2"] == 70   # y + height


class TestMCCDetector:
    """Test MCC detector."""
    
    def test_detector_initialization(self):
        """Test MCC detector initialization."""
        detector = MCCDetector()
        
        assert detector.expected_patches == 24
        assert detector.grid_rows == 4
        assert detector.grid_cols == 6
    
    def test_detect_patches_generates_24_patches(self):
        """Test that detect_patches generates 24 patches."""
        detector = MCCDetector()
        
        # Create a dummy image
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        patches = detector.detect_patches(image)
        
        assert len(patches) == 24
        assert all(isinstance(p, BoundingBox) for p in patches)
    
    def test_patches_have_correct_labels(self):
        """Test that patches have correct labels."""
        detector = MCCDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        patches = detector.detect_patches(image)
        
        # Check first and last patch labels
        assert "Patch_00" in patches[0].label
        assert "Patch_23" in patches[23].label
    
    def test_detect_all_returns_dict(self):
        """Test that detect_all returns proper dictionary."""
        detector = MCCDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        result = detector.detect_all(image)
        
        assert "chart" in result
        assert "patches" in result
        assert "num_patches" in result
        assert result["num_patches"] == 24


class TesteSFRDetector:
    """Test eSFR detector."""
    
    def test_detector_initialization(self):
        """Test eSFR detector initialization."""
        detector = eSFRDetector()
        
        assert detector.expected_regions == 5
    
    def test_detect_standard_positions_generates_5_regions(self):
        """Test that standard positions generates 5 regions."""
        detector = eSFRDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        regions = detector.detect_standard_positions(image)
        
        assert len(regions) == 5
        assert all(isinstance(r, BoundingBox) for r in regions)
    
    def test_standard_positions_have_correct_labels(self):
        """Test that standard positions have correct labels."""
        detector = eSFRDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        regions = detector.detect_standard_positions(image)
        labels = [r.label for r in regions]
        
        assert "SFR_Center" in labels
        assert "SFR_TopLeft" in labels
        assert "SFR_TopRight" in labels
        assert "SFR_BottomLeft" in labels
        assert "SFR_BottomRight" in labels
    
    def test_detect_all_with_standard_positions(self):
        """Test detect_all with standard positions."""
        detector = eSFRDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        result = detector.detect_all(image, use_standard_positions=True)
        
        assert "regions" in result
        assert "num_regions" in result
        assert result["num_regions"] == 5


class TestDynamicRangeDetector:
    """Test Dynamic Range detector."""

    def test_detector_initialization(self):
        """Test Dynamic Range detector initialization."""
        detector = DynamicRangeDetector()
        assert detector is not None

    def test_detect_patches_36_patches(self):
        """Test detecting 36 patches."""
        detector = DynamicRangeDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)

        patches = detector.detect_patches(image, num_patches=36)

        assert len(patches) == 36
        assert all(isinstance(p, BoundingBox) for p in patches)

    def test_detect_patches_21_patches(self):
        """Test detecting 21 patches (Xyla 21)."""
        detector = DynamicRangeDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)

        patches = detector.detect_patches(image, num_patches=21)

        assert len(patches) == 21

    def test_detect_all_returns_dict(self):
        """Test that detect_all returns proper dictionary."""
        detector = DynamicRangeDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)

        result = detector.detect_all(image, num_patches=36)

        assert "patches" in result
        assert "num_patches" in result
        assert result["num_patches"] == 36


class TestCheckerboardDetector:
    """Test Checkerboard detector."""

    def test_detector_initialization(self):
        """Test Checkerboard detector initialization."""
        detector = CheckerboardDetector()
        assert detector is not None

    def test_detect_grid_regions(self):
        """Test detecting grid regions."""
        detector = CheckerboardDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)

        regions = detector.detect_grid_regions(image, grid_size=(10, 10))

        assert len(regions) == 100  # 10x10 grid
        assert all(isinstance(r, BoundingBox) for r in regions)

    def test_detect_all_returns_dict(self):
        """Test that detect_all returns proper dictionary."""
        detector = CheckerboardDetector()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)

        result = detector.detect_all(image)

        assert "corners" in result
        assert "regions" in result
        assert "num_corners" in result
        assert "num_regions" in result


class TestHelperFunctions:
    """Test helper functions."""

    def test_convert_boxes_to_patches(self):
        """Test converting boxes to patches."""
        boxes = [
            BoundingBox(10, 20, 100, 50, label="Patch_01"),
            BoundingBox(120, 20, 100, 50, label="Patch_02"),
        ]

        patches = convert_boxes_to_patches(boxes)

        assert len(patches) == 2
        assert patches[0]["id"] == "Patch_01"
        assert patches[1]["id"] == "Patch_02"

    def test_filter_boxes_by_area(self):
        """Test filtering boxes by area."""
        boxes = [
            BoundingBox(0, 0, 10, 10),   # area = 100
            BoundingBox(0, 0, 20, 20),   # area = 400
            BoundingBox(0, 0, 30, 30),   # area = 900
        ]

        filtered = filter_boxes_by_area(boxes, min_area=200, max_area=500)

        assert len(filtered) == 1
        assert filtered[0].area == 400

    def test_sort_boxes_grid(self):
        """Test sorting boxes in grid order."""
        boxes = [
            BoundingBox(100, 100, 50, 50, label="BottomRight"),
            BoundingBox(0, 0, 50, 50, label="TopLeft"),
            BoundingBox(100, 0, 50, 50, label="TopRight"),
            BoundingBox(0, 100, 50, 50, label="BottomLeft"),
        ]

        sorted_boxes = sort_boxes_grid(boxes, rows=2, cols=2)

        # Should be sorted top-to-bottom, left-to-right
        assert sorted_boxes[0].label == "TopLeft"
        assert sorted_boxes[1].label == "TopRight"
        assert sorted_boxes[2].label == "BottomLeft"
        assert sorted_boxes[3].label == "BottomRight"


class TestAutoDetection:
    """Test automatic chart detection."""

    def test_auto_detect_chart_type_with_invalid_path(self):
        """Test auto detection with invalid path."""
        chart_type = auto_detect_chart_type("nonexistent.jpg")
        assert chart_type == "unknown"

    @pytest.mark.skipif(not Path("charts").exists(), reason="Charts folder not available")
    def test_detect_chart_auto_with_real_chart(self):
        """Test automatic detection with real chart."""
        charts_dir = Path("charts")

        # Find first available chart
        chart_files = list(charts_dir.glob("*.png")) + list(charts_dir.glob("*.jpg"))

        if chart_files:
            result = detect_chart_auto(str(chart_files[0]))

            assert "chart_type" in result
            assert result["chart_type"] in ["mcc", "esfr", "dynamic_range", "checkerboard"]

