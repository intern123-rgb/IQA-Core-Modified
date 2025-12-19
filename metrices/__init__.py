"""
KPI Framework for ISP Evaluation.

Modular metric calculator architecture with composition pattern.
"""

from .types import (
    EvaluationMode,
    KPIType,
    ModeContext,
    KPIResult,
)

from .base import MetricCalculator

from .calculators import (
    SNRCalculator,
    MTFCalculator,
    DynamicRangeCalculator,
    ExposureErrorCalculator,
    WhiteBalanceErrorCalculator,
    ColorAccuracyCalculator,
    ChromaSaturationCalculator,
    ContrastCalculator,
    # Modular uniformity calculators
    LuminanceUniformityCalculator,
    VignettingCalculator,
    ColorShadingCalculator,
    DefectivePixelCalculator,
    PRNUCalculator,
    UniformityProfileCalculator,
    # Texture analysis calculators
    TextureMTFCalculator,
    TextureAcutanceCalculator,
    TextureBlurCalculator,
)

__all__ = [
    # Type definitions
    "EvaluationMode",
    "KPIType",
    "ModeContext",
    "KPIResult",
    # Modular calculators
    "MetricCalculator",
    "SNRCalculator",
    "MTFCalculator",
    "DynamicRangeCalculator",
    "ExposureErrorCalculator",
    "WhiteBalanceErrorCalculator",
    "ColorAccuracyCalculator",
    "ChromaSaturationCalculator",
    "ContrastCalculator",
    # Modular uniformity calculators
    "LuminanceUniformityCalculator",
    "VignettingCalculator",
    "ColorShadingCalculator",
    "DefectivePixelCalculator",
    "PRNUCalculator",
    "UniformityProfileCalculator",
    # Texture analysis calculators
    "TextureMTFCalculator",
    "TextureAcutanceCalculator",
    "TextureBlurCalculator",
]
