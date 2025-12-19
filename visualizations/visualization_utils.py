# visualizations/visualization_utils.py
"""
Visualization utilities for chart processors.

Provides functions to create detection and results visualizations
for different chart types.
"""

from typing import Dict, List, Any, Optional
from pathlib import Path
import numpy as np
import cv2

# Try to import matplotlib
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import Rectangle
    MATPLOTLIB_AVAILABLE = True
except (ImportError, Exception) as e:
    print(f"[WARN] Matplotlib not available: {e}")
    MATPLOTLIB_AVAILABLE = False


def create_detection_visualization(image: np.ndarray,
                                   regions: List[Any],
                                   chart_boundary: Optional[Any],
                                   chart_type: str,
                                   output_path: str) -> None:
    """
    Create visualization of detected regions.

    Args:
        image: Original image (BGR)
        regions: List of detected regions/patches
        chart_boundary: Optional chart boundary box
        chart_type: Type of chart ('mcc', 'esfr', 'dynamic_range')
        output_path: Path to save visualization
    """
    if not MATPLOTLIB_AVAILABLE:
        print("[WARN] Matplotlib not available, skipping visualization")
        return

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))

    # Convert BGR to RGB for matplotlib
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    ax.imshow(image_rgb)

    # Draw chart boundary if available (for MCC)
    if chart_boundary is not None:
        rect = Rectangle(
            (chart_boundary.x, chart_boundary.y),
            chart_boundary.width,
            chart_boundary.height,
            linewidth=3,
            edgecolor='lime',
            facecolor='none',
            label='Chart Boundary'
        )
        ax.add_patch(rect)
        ax.text(
            chart_boundary.x,
            chart_boundary.y - 10,
            f"{chart_type.upper()} Chart",
            color='lime',
            fontsize=12,
            fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.7)
        )

    # Draw bounding boxes for regions/patches
    for i, region in enumerate(regions):

        label_text = getattr(region, 'label', f"R{i+1}")

        # ✅ Preferred: draw true quadrilateral if available
        if hasattr(region, "corners") and region.corners is not None and len(region.corners) == 4:
            poly = mpatches.Polygon(
                region.corners,
                closed=True,
                fill=False,
                edgecolor='yellow',
                linewidth=2.5
            )
            ax.add_patch(poly)

            # Center for label
            cx = np.mean(region.corners[:, 0])
            cy = np.mean(region.corners[:, 1])

        # 🔁 Fallback: axis-aligned rectangle
        else:
            if isinstance(region, dict):
                x = region.get('x', 0)
                y = region.get('y', 0)
                width = region.get('width', 0)
                height = region.get('height', 0)
                label_text = region.get('label', label_text)
            else:
                x = region.x
                y = region.y
                width = region.width
                height = region.height

            rect = Rectangle(
                (x, y),
                width,
                height,
                linewidth=2.0,
                edgecolor='yellow',
                facecolor='none'
            )
            ax.add_patch(rect)

            cx = x + width / 2
            cy = y + height / 2

        # Label
        ax.text(
            cx,
            cy,
            label_text,
            color='yellow',
            fontsize=9,
            ha='center',
            va='center',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.6)
        )

    # Set title and labels
    ax.set_title(
        f'{chart_type.upper()} Chart Detection - {len(regions)} Regions Detected',
        fontsize=14,
        fontweight='bold',
        pad=20
    )
    ax.axis('off')

    # Add legend
    if chart_boundary is not None:
        ax.legend(loc='upper right', fontsize=10)

    # Save
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"[VIZ] Saved detection visualization: {output_path}")


def create_mcc_results_visualization(kpi_results, output_path):
    """Import and call MCC visualization."""
    from .viz_mcc import create_mcc_results_visualization as _create_mcc
    return _create_mcc(kpi_results, output_path)


def create_esfr_results_visualization(kpi_results, output_path):
    """Import and call eSFR visualization."""
    from .viz_esfr import create_esfr_results_visualization as _create_esfr
    return _create_esfr(kpi_results, output_path)


def create_texture_results_visualization(kpi_results, output_path):
    """Import and call Texture visualization."""
    from .viz_texture import create_texture_results_visualization as _create_texture
    return _create_texture(kpi_results, output_path)


def create_dynamic_range_results_visualization(kpi_results, output_path):
    """Import and call Dynamic Range visualization."""
    from .viz_dynamic_range import create_dynamic_range_results_visualization as _create_dr
    return _create_dr(kpi_results, output_path)


__all__ = [
    'create_detection_visualization',
    'create_mcc_results_visualization',
    'create_esfr_results_visualization',
    'create_dynamic_range_results_visualization',
]
