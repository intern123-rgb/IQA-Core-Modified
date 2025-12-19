"""
Abstract base class for metric calculators.

This module defines the MetricCalculator abstract base class that all
individual metric calculators must inherit from.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional, Union, List
import numpy as np

from .types import KPIType, ModeContext


class MetricCalculator(ABC):
    """
    Abstract base class for individual metric calculators.

    Each metric calculator is responsible for calculating a single KPI metric.
    Calculators can be chart-agnostic or chart-specific depending on their
    data requirements.

    Design Principles:
    - Single Responsibility: Each calculator handles ONE metric
    - Reusability: Chart-agnostic metrics can be shared across chart types
    - Modularity: Each metric in its own file for easy testing and maintenance
    """

    def __init__(self, **config):
        """
        Initialize the metric calculator.

        Args:
            **config: Configuration parameters specific to this metric
        """
        self.config = config

    @abstractmethod
    def get_metric_type(self) -> KPIType:
        """
        Return the KPI type this calculator computes.

        Returns:
            KPIType enum value
        """
        pass

    @abstractmethod
    def calculate(self,
                  image: Union[np.ndarray, List[np.ndarray]],
                  patches: Any,
                  mode_context: Optional[ModeContext] = None,
                  is_iq_analysis: bool = False,
                  **kwargs) -> Any:
        """
        Calculate the metric.

        Args:
            image: Input image(s) as numpy array(s)
            patches: ROI patches for the image
            mode_context: Mode context with mode-specific parameters
            is_iq_analysis: If True, return full analysis data for plotting
            **kwargs: Additional metric-specific arguments

        Returns:
            float: Metric value (if is_iq_analysis=False)
            Dict: Full analysis data (if is_iq_analysis=True)
        """
        pass

    def get_display_name(self) -> str:
        """
        Return human-readable metric name.

        Returns:
            Display name for the metric
        """
        return self.get_metric_type().value.replace('_', ' ').title()

    def get_description(self) -> str:
        """
        Return metric description.

        Returns:
            Description of what this metric measures
        """
        return f"Calculator for {self.get_display_name()}"

    def requires_reference_data(self) -> bool:
        """
        Indicate if this metric requires reference data (e.g., MCC color values).

        Returns:
            True if reference data is required, False otherwise
        """
        return False

    def is_chart_agnostic(self) -> bool:
        """
        Indicate if this metric can be applied to any chart type.

        Returns:
            True if chart-agnostic, False if chart-specific
        """
        return True

    def __repr__(self) -> str:
        """String representation of the calculator."""
        return f"{self.__class__.__name__}(metric={self.get_metric_type().value})"
