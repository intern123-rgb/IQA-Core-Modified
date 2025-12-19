"""
Type definitions for KPI metrics framework.

This module contains enumerations and data classes used throughout the KPI system.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Union


# ==================== Enumerations ====================

class EvaluationMode(Enum):
    """Supported evaluation modes."""
    ST = "ST"
    G3 = "G3"
    DEFAULT = "default"


class KPIType(Enum):
    """Enumeration of supported KPI metric types."""
    SNR_Y = "snr_y"
    MTF50 = "mtf50"
    MTF20 = "mtf20"
    DYNAMIC_RANGE = "dynamic_range"

    # Uniformity metrics (modular architecture)
    LUMINANCE_UNIFORMITY = "luminance_uniformity"
    VIGNETTING = "vignetting"
    COLOR_SHADING = "color_shading"
    DEFECTIVE_PIXELS = "defective_pixels"
    PRNU = "prnu"
    UNIFORMITY_PROFILE = "uniformity_profile"

    MEAN_EXPOSURE_ERROR = "Mean_Exposure_Error"
    MEAN_WHITE_BALANCE_ERROR = "Mean_White_Balance_Error"
    COLOR_ACCURACY_ERROR = "Color_Accuracy_Error"
    MEAN_CHROMA_SATURATION_ERROR = "Mean_Chroma_Saturation_Error"
    CONTRAST_ERROR = "Contrast_Error"
    SUBJECTIVE_ERROR = "Subjective_Error"

    # Texture analysis metrics (Spilled Coins / Dead Leaves)
    TEXTURE_MTF = "texture_mtf"
    TEXTURE_ACUTANCE = "texture_acutance"
    TEXTURE_SQF = "texture_sqf"
    TEXTURE_BLUR = "texture_blur"
    LOG_F_CONTRAST = "log_f_contrast"
    TEXTURE_LOSS = "texture_loss"

    # New KPIs
    LATERAL_CHROMATIC_ABERRATION = "lateral_chromatic_aberration"
    TEMPORAL_NOISE = "temporal_noise"
    VEILING_GLARE = "veiling_glare"
    FLARE = "flare"
    FOV = "fov"
    HDR_DYNAMIC_RANGE = "hdr_dynamic_range"
    AUTO_EXPOSURE_PERFORMANCE = "auto_exposure_performance"
    AUTO_WHITE_BALANCE_PERFORMANCE = "auto_white_balance_performance"
    ISO_SENSITIVITY = "iso_sensitivity"
    AUTOFOCUS_CONSISTENCY = "autofocus_consistency"
    DISTORTION = "distortion"


# ==================== Data Classes ====================

@dataclass
class ModeContext:
    """Context information for mode-specific evaluation."""
    mode: EvaluationMode
    gamma: Optional[float] = None
    contrast_values: Optional[List[float]] = None

    @classmethod
    def from_mode_and_kwargs(cls, mode: str, **kwargs) -> 'ModeContext':
        """Create ModeContext from mode string and kwargs.

        Args:
            mode: Mode name as string (e.g., 'ST', 'G3')
            **kwargs: Mode-specific parameters

        Returns:
            ModeContext instance configured for the mode
        """
        try:
            eval_mode = EvaluationMode[mode.upper()]
        except KeyError:
            eval_mode = EvaluationMode.DEFAULT

        if eval_mode == EvaluationMode.G3:
            gamma = kwargs.get('gamma', 1.0)
            # Handle gamma as various input types
            if isinstance(gamma, (list, tuple)) and len(gamma):
                gamma = float(gamma[0])
            elif isinstance(gamma, (int, float)):
                gamma = float(gamma)
            else:
                gamma = 1.0
            return cls(mode=eval_mode, gamma=gamma)

        elif eval_mode == EvaluationMode.ST:
            contrast_values = kwargs.get('contrast_values')
            if contrast_values is None:
                contrast_values = [0, -1.0, -0.5, 0.0, 0.0, 0.5, 0.7, 1.0]
            return cls(mode=eval_mode, contrast_values=contrast_values)

        return cls(mode=eval_mode)

    def get_contrast_params(self) -> Union[List[float], float]:
        """Get contrast-related parameters based on mode.

        Returns:
            Gamma value for G3 mode, contrast_values list for ST mode
        """
        if self.mode == EvaluationMode.G3:
            return self.gamma if self.gamma is not None else 1.0, "G3"
        elif self.mode == EvaluationMode.ST:
            return self.contrast_values if self.contrast_values is not None else [], "ST"
        return []


@dataclass
class KPIResult:
    """Result of a single KPI calculation."""
    kpi_type: KPIType
    raw_value: float
    scale_factor: float = 1.0
    scaled_value: float = field(init=False)
    bonus_score: float = 1.0
    bonus_scaled_value: float = field(init=False)
    mode_bounds: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        """Calculate derived values after initialization."""
        self.scaled_value = self.raw_value * self.scale_factor
        self.bonus_scaled_value = self.scaled_value * self.bonus_score

    def to_dict(self) -> Dict[str, float]:
        """Convert result to dictionary output format.

        Returns:
            Dictionary with raw, scaled, and bonus-scaled values
        """
        key = self.kpi_type.value
        return {
            key: self.raw_value,
            f"scaled_{key}": self.scaled_value,
            f"bonus_scaled_{key}": self.bonus_scaled_value,
        }
