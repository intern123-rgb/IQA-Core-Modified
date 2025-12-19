"""
Pytest configuration and shared fixtures for KPI Framework tests.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
import numpy as np
import json

from metrices import (
    KPIType,
    EvaluationMode,
    ModeContext,
    KPIResult,
)

from __test__.utils.raw_loader import create_synthetic_raw_image, save_raw_image
from __test__.utils.patch_generator import generate_mcc_patches, generate_sfr_patches


# ==================== Path Fixtures ====================

@pytest.fixture(scope="session")
def workspace_root():
    """Get workspace root directory."""
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def dataset_dir(workspace_root):
    """Get dataset directory."""
    return workspace_root / "dataset"


@pytest.fixture(scope="session")
def charts_dir(workspace_root):
    """Get charts directory."""
    return workspace_root / "charts"


@pytest.fixture(scope="session")
def test_data_dir(workspace_root):
    """Get test data directory."""
    return workspace_root / "__test__" / "test_data"


@pytest.fixture(scope="function")
def temp_output_dir():
    """Create temporary output directory for each test."""
    temp_dir = tempfile.mkdtemp(prefix="kpi_test_")
    yield Path(temp_dir)
    # Cleanup after test
    shutil.rmtree(temp_dir, ignore_errors=True)


# ==================== Configuration Fixtures ====================

@pytest.fixture(scope="function")
def mock_config_dir(temp_output_dir):
    """Create mock configuration directory with JSON files."""
    config_dir = temp_output_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    
    # Create scales.json
    scales = {
        "snr_y": 2.0,
        "mtf50": 100.0,
        "mtf20": 100.0,
        "dynamic_range": 100.0,
        "Mean_Exposure_Error": 5.0,
        "Mean_White_Balance_Error": 10.0,
        "Color_Accuracy_Error": 10.0,
        "Mean_Chroma_Saturation_Error": 10.0,
        "Contrast_Error": 100.0,
    }
    with open(config_dir / "scales.json", 'w') as f:
        json.dump(scales, f, indent=2)
    
    # Create mode_bounds.json
    mode_bounds = {
        "snr_y": {"min": 80, "target": 100, "max": 120},
        "mtf50": {"min": 40, "target": 50, "max": 60},
        "mtf20": {"min": 70, "target": 80, "max": 90},
    }
    with open(config_dir / "mode_bounds.json", 'w') as f:
        json.dump(mode_bounds, f, indent=2)
    
    # Create parent_scales.json
    parent_scales = {
        "sharpness": 1.0,
        "noise": 1.0,
        "color": 1.0,
    }
    with open(config_dir / "parent_scales.json", 'w') as f:
        json.dump(parent_scales, f, indent=2)
    
    return config_dir


# ==================== Image Fixtures ====================

@pytest.fixture(scope="function")
def mock_raw_image():
    """Create a mock RAW image for testing."""
    return create_synthetic_raw_image(
        width=1280,
        height=720,
        pattern="gradient",
        bit_depth=10
    )


@pytest.fixture(scope="function")
def mock_raw_image_path(temp_output_dir, mock_raw_image):
    """Create and save a mock RAW image file."""
    image_path = temp_output_dir / "test_image.raw"
    save_raw_image(mock_raw_image, str(image_path), bit_depth=10)
    return str(image_path)


# ==================== Chart Image Fixtures ====================

@pytest.fixture(scope="session")
def mcc_chart_path(charts_dir):
    """Get MacBeth Color Checker chart path."""
    # Using the ColorChecker Classic chart
    chart_path = charts_dir / "msccc_colorchecker_classic_front.jpg"
    if chart_path.exists():
        return str(chart_path)
    return None


@pytest.fixture(scope="session")
def esfr_chart_path(charts_dir):
    """Get eSFR chart path."""
    # Using the eSFR ISO chart
    chart_path = charts_dir / "esfrmulti_1.png"
    if chart_path.exists():
        return str(chart_path)
    # Fallback to enhanced ISO 12233
    chart_path = charts_dir / "iso12233_enhanced_2.png"
    if chart_path.exists():
        return str(chart_path)
    return None


@pytest.fixture(scope="session")
def sfr_plus_chart_path(charts_dir):
    """Get SFRplus chart path."""
    chart_path = charts_dir / "sfrplus_4_1_1.png"
    if chart_path.exists():
        return str(chart_path)
    return None


@pytest.fixture(scope="session")
def dynamic_range_chart_path(charts_dir):
    """Get dynamic range chart path."""
    # Using the 36-patch dynamic range chart
    chart_path = charts_dir / "DR36Color_1-layer_min-reflections_800W.png"
    if chart_path.exists():
        return str(chart_path)
    # Fallback to Xyla 21 step chart
    chart_path = charts_dir / "xyla21_1.jpg"
    if chart_path.exists():
        return str(chart_path)
    return None


@pytest.fixture(scope="session")
def checkerboard_chart_path(charts_dir):
    """Get checkerboard chart path for texture/distortion analysis."""
    chart_path = charts_dir / "checkerboard_10_12h_1_2.png"
    if chart_path.exists():
        return str(chart_path)
    return None


@pytest.fixture(scope="session")
def all_chart_paths(mcc_chart_path, esfr_chart_path, sfr_plus_chart_path,
                    dynamic_range_chart_path, checkerboard_chart_path):
    """Get dictionary of all available chart paths."""
    return {
        "mcc": mcc_chart_path,
        "esfr": esfr_chart_path,
        "sfr_plus": sfr_plus_chart_path,
        "dynamic_range": dynamic_range_chart_path,
        "checkerboard": checkerboard_chart_path,
    }


# ==================== Patch Fixtures ====================

@pytest.fixture(scope="function")
def mock_mcc_patches():
    """Generate mock MCC patches."""
    return generate_mcc_patches(image_width=1280, image_height=720, num_patches=24)


@pytest.fixture(scope="function")
def mock_sfr_patches():
    """Generate mock SFR patches."""
    return generate_sfr_patches(image_width=1280, image_height=720, num_patches=5)


# ==================== Mode Context Fixtures ====================

@pytest.fixture(scope="function")
def mode_context_default():
    """Create default mode context."""
    return ModeContext.from_mode_and_kwargs("default")


@pytest.fixture(scope="function")
def mode_context_st():
    """Create ST mode context."""
    return ModeContext.from_mode_and_kwargs("ST", contrast_values=[0, -1.0, -0.5, 0.0, 0.0, 0.5, 0.7, 1.0])


@pytest.fixture(scope="function")
def mode_context_g3():
    """Create G3 mode context."""
    return ModeContext.from_mode_and_kwargs("G3", gamma=2.2)


# ==================== KPI Type Fixtures ====================

@pytest.fixture(scope="session")
def all_kpi_types():
    """Get list of all implemented KPI types."""
    return [
        KPIType.SNR_Y,
        KPIType.MTF50,
        KPIType.MTF20,
        KPIType.DYNAMIC_RANGE,
        KPIType.MEAN_EXPOSURE_ERROR,
        KPIType.MEAN_WHITE_BALANCE_ERROR,
        KPIType.COLOR_ACCURACY_ERROR,
        KPIType.MEAN_CHROMA_SATURATION_ERROR,
        KPIType.CONTRAST_ERROR,
    ]


@pytest.fixture(scope="session")
def mcc_kpi_types():
    """Get list of MCC-based KPI types."""
    return [
        KPIType.SNR_Y,
        KPIType.MEAN_EXPOSURE_ERROR,
        KPIType.MEAN_WHITE_BALANCE_ERROR,
        KPIType.COLOR_ACCURACY_ERROR,
        KPIType.MEAN_CHROMA_SATURATION_ERROR,
        KPIType.CONTRAST_ERROR,
    ]


@pytest.fixture(scope="session")
def sfr_kpi_types():
    """Get list of SFR-based KPI types."""
    return [
        KPIType.MTF50,
        KPIType.MTF20,
    ]

