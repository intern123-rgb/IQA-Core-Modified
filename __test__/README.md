# Test Suite Documentation

## Overview

Comprehensive test suite for the KPI evaluation system with chart processor architecture.
Tests cover chart detection, KPI calculation, and the complete workflow.

## Test Structure

```
__test__/
├── README.md                               # This file
├── conftest.py                             # Pytest configuration and fixtures
├── test_data/                              # Test data and fixtures
│   ├── mock_images/                        # Mock/synthetic test images
│   ├── mock_patches/                       # Mock patch data
│   └── expected_results/                   # Expected KPI values/ranges
├── utils/                                  # Test utilities
│   ├── __init__.py     
│   ├── raw_loader.py                       # RAW image loading utilities
│   ├── patch_generator.py                  # Patch/ROI generation utilities
│   └── validation.py                       # Result validation utilities
├── unit/                                   # Unit tests
│   ├── __init__.py     
│   ├── test_mcc_calculator.py              # MCCCalculator tests
│   ├── test_sfr_calculator.py              # SFRCalculator tests
│   ├── test_dynamic_range_calculator.py    # DynamicRangeCalculator tests
│   ├── test_mode_context.py                # ModeContext tests
│   └── test_kpi_result.py                  # KPIResult tests
├── integration/                            # Integration tests
│   ├── __init__.py     
│   ├── test_kpi_evaluation_manager.py      # KPIEvaluationManager tests
│   ├── test_multi_kpi_evaluation.py        # Multi-KPI workflow tests
│   ├── test_mode_aware_evaluation.py       # Mode-aware evaluation tests
│   └── test_configuration_loading.py       # Configuration loading tests
└── e2e/                                    # End-to-end tests
    ├── __init__.py     
    ├── test_real_images_mcc.py             # Real MCC image tests
    ├── test_real_images_sfr.py             # Real SFR image tests
    └── test_lighting_conditions.py         # Multi-lighting condition tests

## Test Data

### Test Charts (from `charts/` folder)
- **Location:** `charts/` (relative to workspace root)
- **Format:** PNG/JPG reference charts
- **Available Charts:**
  - `msccc_colorchecker_classic_front.jpg` - MacBeth Color Checker (MCC)
  - `esfrmulti_1.png` - eSFR ISO chart for MTF/sharpness
  - `iso12233_enhanced_2.png` - Enhanced ISO 12233 chart
  - `sfrplus_4_1_1.png` - SFRplus chart
  - `DR36Color_1-layer_min-reflections_800W.png` - 36-patch dynamic range chart
  - `xyla21_1.jpg` - Xyla 21-step grayscale chart
  - `checkerboard_10_12h_1_2.png` - Checkerboard for texture/distortion
  - And 25+ additional charts for various KPI testing

### Dataset Images
- **Location:** `dataset/` (relative to workspace root)
- **Format:** 1280x720, 10-bit Bayer RAW (RGGB pattern)
- **Types:**
  - `blc/` - Black level correction images
  - `cc/` - Color Checker images (7 lighting conditions)
  - `cc+esfr/` - Combined Color Checker + eSFR chart
  - `lsc/` - Lens shading correction images

### Lighting Conditions
1. **A_light_lux2000** - Incandescent A light, 2000 lux
2. **cwf_lux100** - Cool White Fluorescent, 100 lux
3. **cwf_lux1250** - Cool White Fluorescent, 1250 lux
4. **d65** - D65 daylight (6500K)
5. **horizon_lux1300** - Horizon light, 1300 lux
6. **tl84_lux1000** - TL84 fluorescent, 1000 lux
7. **u35_lux1000** - U35 light, 1000 lux

## Running Tests

### Run All Tests
```bash
pytest __test__/
```

### Run Unit Tests Only
```bash
pytest __test__/unit/
```

### Run Integration Tests Only
```bash
pytest __test__/integration/
```

### Run End-to-End Tests Only
```bash
pytest __test__/e2e/
```

### Run Specific Test File
```bash
pytest __test__/unit/test_mcc_calculator.py
```

### Run with Coverage
```bash
pytest __test__/ --cov=metrices --cov-report=html
```

### Run with Verbose Output
```bash
pytest __test__/ -v
```

## Test Coverage Goals

### Unit Tests
- **MCCCalculator:** 6 KPIs (SNR_Y, MEAN_EXPOSURE_ERROR, MEAN_WHITE_BALANCE_ERROR, COLOR_ACCURACY_ERROR, MEAN_CHROMA_SATURATION_ERROR, CONTRAST_ERROR)
- **SFRCalculator:** 2 KPIs (MTF50, MTF20)
- **DynamicRangeCalculator:** 1 KPI (DYNAMIC_RANGE)
- **ModeContext:** Mode creation, parameter extraction
- **KPIResult:** Result calculation, dictionary conversion

### Integration Tests
- **KPIEvaluationManager:** Calculator registration, configuration loading
- **Multi-KPI Evaluation:** Batch evaluation, patch selection
- **Mode-Aware Evaluation:** ST, G3, default modes
- **Configuration Loading:** scales.json, mode_bounds.json, parent_scales.json

### End-to-End Tests
- **Real Image Processing:** Full pipeline with dataset images
- **Lighting Condition Variation:** KPI stability across lighting conditions
- **Error Handling:** Invalid inputs, missing files, corrupted data

## Expected Test Results

### Validation Strategy
- **Range-based validation:** KPI values should fall within expected ranges (not exact values)
- **Relative validation:** Compare KPIs across lighting conditions for consistency
- **Regression validation:** Compare against baseline results to detect regressions

### Expected Ranges (Approximate)
- **SNR_Y:** 20-50 dB (depends on lighting)
- **MTF50:** 0.2-0.8 cycles/pixel
- **MTF20:** 0.4-1.2 cycles/pixel
- **MEAN_EXPOSURE_ERROR:** 0-20 (lower is better)
- **MEAN_WHITE_BALANCE_ERROR:** 0-15 (lower is better)
- **COLOR_ACCURACY_ERROR (ΔE 2000):** 0-10 (lower is better)
- **MEAN_CHROMA_SATURATION_ERROR:** 0-10 (lower is better)
- **CONTRAST_ERROR:** 0-1 (lower is better)
- **DYNAMIC_RANGE:** 0-1 (lower is better)

## Dependencies

### Required Packages
```bash
pip install pytest pytest-cov numpy opencv-python
```

### Optional (for RAW processing)
```bash
# Clone openISP for RAW to RGB conversion
git clone https://github.com/cruxopen/openISP.git
```

## Notes

- Tests use mock data for unit tests to ensure fast execution
- Integration tests use small synthetic images
- End-to-end tests use real dataset images (slower but comprehensive)
- All tests should be deterministic and reproducible
- Tests should not modify the dataset images

