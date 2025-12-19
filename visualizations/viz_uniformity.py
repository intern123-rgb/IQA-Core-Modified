# visualizations/viz_uniformity.py
"""
Uniformity Analysis Visualization Module.

Creates comprehensive 3×2 grid visualization for uniformity/flat field analysis
following industry standards (Imatest Flat Field, ISO 17850).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from typing import Dict, Any
import cv2
from skimage import io


def visualize_uniformity_analysis(
    image_path: str,
    uniformity_data: Dict[str, Any],
    output_path: str,
    gamma: float = 0.5
) -> None:
    """
    Create comprehensive uniformity analysis visualization.
    
    Creates 3×2 grid with 6 plots:
    1. Luminance contour map (top left)
    2. Vignetting f-stop map (top right)
    3. Color shading map (middle left)
    4. Hot/dead pixel map (middle right)
    5. Uniformity profiles (bottom left)
    6. Summary statistics (bottom right)
    
    Args:
        image_path: Path to input image
        uniformity_data: Comprehensive uniformity analysis data
        output_path: Path to save visualization
        gamma: Camera gamma value
    """
    # Create figure with 3×2 grid
    fig = plt.figure(figsize=(20, 15))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # Extract data
    lum_analysis = uniformity_data['luminance_analysis']
    vig_analysis = uniformity_data['vignetting_analysis']
    color_shading = uniformity_data['color_shading']
    defective_pixels = uniformity_data['defective_pixels']
    profiles = uniformity_data['uniformity_profiles']
    summary = uniformity_data['summary']
    metadata = uniformity_data['metadata']
    
    # Plot 1: Luminance Contour Map (Top Left)
    ax1 = fig.add_subplot(gs[0, 0])
    _plot_luminance_contour(ax1, lum_analysis, metadata)
    
    # Plot 2: Vignetting F-stop Map (Top Right)
    ax2 = fig.add_subplot(gs[0, 1])
    _plot_vignetting_contour(ax2, vig_analysis, metadata)
    
    # Plot 3: Color Shading Map (Middle Left)
    ax3 = fig.add_subplot(gs[1, 0])
    _plot_color_shading(ax3, color_shading)
    
    # Plot 4: Hot/Dead Pixel Map (Middle Right)
    ax4 = fig.add_subplot(gs[1, 1])
    _plot_defective_pixels(ax4, image_path, defective_pixels, metadata)
    
    # Plot 5: Uniformity Profiles (Bottom Left)
    ax5 = fig.add_subplot(gs[2, 0])
    _plot_uniformity_profiles(ax5, profiles)
    
    # Plot 6: Summary Statistics (Bottom Right)
    ax6 = fig.add_subplot(gs[2, 1])
    _plot_summary_statistics(ax6, summary, lum_analysis, vig_analysis, 
                            color_shading, defective_pixels, metadata)
    
    # Overall title
    fig.suptitle('Uniformity / Flat Field Analysis', 
                fontsize=16, fontweight='bold', y=0.995)
    
    # Save figure
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[Uniformity] Visualization saved to: {output_path}")


def _plot_luminance_contour(ax, lum_analysis: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    """Plot luminance uniformity contour map."""
    smoothed_lum = lum_analysis['smoothed_map']
    max_value = lum_analysis['max_value']
    max_loc = lum_analysis['max_location']
    corner_size = metadata['corner_size_pixels']
    
    # Normalize to 0-1
    normalized_lum = smoothed_lum / max_value
    
    # Create pseudocolor plot
    im = ax.imshow(normalized_lum, cmap='hot', aspect='auto', vmin=0, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Normalized Luminance', rotation=270, labelpad=20)
    
    # Mark maximum location
    ax.plot(max_loc[0], max_loc[1], 'yo', markersize=12, 
           markeredgewidth=2, markeredgecolor='yellow', fillstyle='none',
           label='Max Luminance')
    
    # Draw corner regions
    height, width = smoothed_lum.shape
    edge_width = max(int(width * 0.02), 10)
    
    # Corner rectangles
    corners = [
        (0, 0),  # UL
        (width - corner_size, 0),  # UR
        (0, height - corner_size),  # LL
        (width - corner_size, height - corner_size)  # LR
    ]
    
    for x, y in corners:
        rect = mpatches.Rectangle((x, y), corner_size, corner_size,
                                  linewidth=2, edgecolor='cyan', facecolor='none')
        ax.add_patch(rect)
    
    ax.set_title('Luminance Uniformity Map', fontsize=12, fontweight='bold')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    ax.legend(loc='upper right', fontsize=9)
    
    # Add text with key metrics
    text_str = f"Max: {max_value:.3f}\n"
    text_str += f"Corner Worst: {lum_analysis['corners']['worst_percent']:.1f}%\n"
    text_str += f"Corner Mean: {lum_analysis['corners']['mean_percent']:.1f}%"
    ax.text(0.02, 0.98, text_str, transform=ax.transAxes,
           fontsize=9, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


def _plot_vignetting_contour(ax, vig_analysis: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    """Plot vignetting (f-stop falloff) contour map."""
    fstop_map = vig_analysis['fstop_map']
    corner_size = metadata['corner_size_pixels']
    gamma = vig_analysis['gamma']
    
    # Create pseudocolor plot (0 to -4 f-stops)
    im = ax.imshow(fstop_map, cmap='hot', aspect='auto', vmin=-4, vmax=0)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('F-stop Loss', rotation=270, labelpad=20)
    
    # Draw corner regions
    height, width = fstop_map.shape
    corners = [
        (0, 0),  # UL
        (width - corner_size, 0),  # UR
        (0, height - corner_size),  # LL
        (width - corner_size, height - corner_size)  # LR
    ]
    
    for x, y in corners:
        rect = mpatches.Rectangle((x, y), corner_size, corner_size,
                                  linewidth=2, edgecolor='cyan', facecolor='none')
        ax.add_patch(rect)
    
    ax.set_title('Vignetting (Light Falloff)', fontsize=12, fontweight='bold')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')

    # Add text with key metrics
    text_str = f"Gamma: {gamma:.2f}\n"
    text_str += f"Worst Corner: {vig_analysis['corners_fstop']['worst']:.2f} f-stops\n"
    text_str += f"Mean Corner: {vig_analysis['corners_fstop']['mean']:.2f} f-stops"
    ax.text(0.02, 0.98, text_str, transform=ax.transAxes,
           fontsize=9, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


def _plot_color_shading(ax, color_shading: Dict[str, Any]) -> None:
    """Plot color shading (R/G ratio) map."""
    rg_map = color_shading['rg_ratio']['map']

    # Create pseudocolor plot
    # Ideal R/G ratio is around 1.0
    vmin = max(0.8, np.nanmin(rg_map))
    vmax = min(1.2, np.nanmax(rg_map))

    im = ax.imshow(rg_map, cmap='RdYlBu_r', aspect='auto', vmin=vmin, vmax=vmax)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('R/G Ratio', rotation=270, labelpad=20)

    ax.set_title('Color Shading (R/G Ratio)', fontsize=12, fontweight='bold')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')

    # Add text with key metrics
    text_str = f"Center: {color_shading['rg_ratio']['center']:.3f}\n"
    text_str += f"Variation: {color_shading['rg_ratio']['variation_percent']:.1f}%\n"
    text_str += f"Range: {color_shading['rg_ratio']['min']:.3f} - {color_shading['rg_ratio']['max']:.3f}"
    ax.text(0.02, 0.98, text_str, transform=ax.transAxes,
           fontsize=9, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


def _plot_defective_pixels(ax, image_path: str, defective_pixels: Dict[str, Any],
                           metadata: Dict[str, Any]) -> None:
    """Plot hot and dead pixel map."""
    # Load image as grayscale for background
    image = io.imread(image_path)
    if len(image.shape) == 3:
        gray = np.mean(image, axis=2)
    else:
        gray = image

    # Normalize
    if gray.dtype == np.uint16:
        gray = gray / 65535.0
    elif gray.dtype == np.uint8:
        gray = gray / 255.0

    # Display grayscale image
    ax.imshow(gray, cmap='gray', aspect='auto')

    # Overlay hot pixels (red X)
    hot_locs = defective_pixels['hot_pixels']['locations']
    if hot_locs:
        hot_x = [loc[0] for loc in hot_locs]
        hot_y = [loc[1] for loc in hot_locs]
        ax.scatter(hot_x, hot_y, c='red', marker='x', s=50, linewidths=2,
                  label=f"Hot Pixels ({defective_pixels['hot_pixels']['count']})", alpha=0.7)

    # Overlay dead pixels (blue dots)
    dead_locs = defective_pixels['dead_pixels']['locations']
    if dead_locs:
        dead_x = [loc[0] for loc in dead_locs]
        dead_y = [loc[1] for loc in dead_locs]
        ax.scatter(dead_x, dead_y, c='blue', marker='o', s=30,
                  label=f"Dead Pixels ({defective_pixels['dead_pixels']['count']})", alpha=0.7)

    ax.set_title('Defective Pixel Map', fontsize=12, fontweight='bold')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    ax.legend(loc='upper right', fontsize=9)

    # Add text with detection info
    text_str = f"Hot Threshold: {defective_pixels['hot_pixels']['threshold']}\n"
    text_str += f"Dead Threshold: {defective_pixels['dead_pixels']['threshold']}\n"
    text_str += f"Hot: {defective_pixels['hot_pixels']['percent']:.4f}%\n"
    text_str += f"Dead: {defective_pixels['dead_pixels']['percent']:.4f}%"
    ax.text(0.02, 0.02, text_str, transform=ax.transAxes,
           fontsize=9, verticalalignment='bottom',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


def _plot_uniformity_profiles(ax, profiles: Dict[str, Any]) -> None:
    """Plot uniformity profiles along key paths."""
    # Extract luminance profiles
    diag_ul_lr = profiles['diagonal_ul_lr']['Y']
    diag_ll_ur = profiles['diagonal_ll_ur']['Y']
    horiz_center = profiles['horizontal_center']['Y']
    vert_center = profiles['vertical_center']['Y']

    # Create x-axis indices
    x_diag = np.arange(len(diag_ul_lr))
    x_horiz = np.arange(len(horiz_center))
    x_vert = np.arange(len(vert_center))

    # Plot profiles
    ax.plot(x_diag, diag_ul_lr, 'r-o', linewidth=2, markersize=6,
           label='Diagonal (UL→LR)', alpha=0.8)
    ax.plot(x_diag, diag_ll_ur, 'b-s', linewidth=2, markersize=6,
           label='Diagonal (LL→UR)', alpha=0.8)
    ax.plot(x_horiz, horiz_center, 'g-^', linewidth=2, markersize=6,
           label='Horizontal (Center)', alpha=0.8)
    ax.plot(x_vert, vert_center, 'm-d', linewidth=2, markersize=6,
           label='Vertical (Center)', alpha=0.8)

    ax.set_title('Luminance Uniformity Profiles', fontsize=12, fontweight='bold')
    ax.set_xlabel('Patch Index')
    ax.set_ylabel('Luminance (normalized)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.grid(True, which='minor', alpha=0.15, linestyle=':', linewidth=0.5)
    ax.minorticks_on()


def _plot_summary_statistics(ax, summary: Dict[str, Any], lum_analysis: Dict[str, Any],
                             vig_analysis: Dict[str, Any], color_shading: Dict[str, Any],
                             defective_pixels: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    """Plot summary statistics panel."""
    ax.axis('off')

    # Build summary text
    summary_text = "═══ UNIFORMITY ANALYSIS SUMMARY ═══\n\n"

    summary_text += "▸ LUMINANCE UNIFORMITY\n"
    summary_text += f"  Max Luminance: {summary['max_luminance']:.3f}\n"
    summary_text += f"  Corner Uniformity: {summary['corner_uniformity_percent']:.1f}%\n"
    summary_text += f"  Edge Uniformity: {summary['edge_uniformity_percent']:.1f}%\n"
    summary_text += f"  Center: {lum_analysis['center']:.3f}\n\n"

    summary_text += "▸ VIGNETTING (LIGHT FALLOFF)\n"
    summary_text += f"  Worst Corner: {summary['vignetting_worst_fstop']:.2f} f-stops\n"
    summary_text += f"  Mean Corner: {vig_analysis['corners_fstop']['mean']:.2f} f-stops\n"
    summary_text += f"  Mean Edge: {vig_analysis['edges_fstop']['mean']:.2f} f-stops\n"
    summary_text += f"  Gamma: {vig_analysis['gamma']:.2f}\n\n"

    summary_text += "▸ COLOR SHADING\n"
    summary_text += f"  R/G Variation: {summary['color_shading_variation_percent']:.1f}%\n"
    summary_text += f"  R/G Center: {color_shading['rg_ratio']['center']:.3f}\n"
    summary_text += f"  B/G Center: {color_shading['bg_ratio']['center']:.3f}\n\n"

    summary_text += "▸ DEFECTIVE PIXELS\n"
    summary_text += f"  Hot Pixels: {summary['hot_pixel_count']} ({summary['hot_pixel_percent']:.4f}%)\n"
    summary_text += f"  Dead Pixels: {summary['dead_pixel_count']} ({summary['dead_pixel_percent']:.4f}%)\n"
    summary_text += f"  Hot Threshold: {defective_pixels['hot_pixels']['threshold']}\n"
    summary_text += f"  Dead Threshold: {defective_pixels['dead_pixels']['threshold']}\n\n"

    summary_text += "▸ SPATIAL NON-UNIFORMITY (PRNU)\n"
    summary_text += f"  Luminance: {summary['prnu_luminance_percent']:.2f}%\n\n"

    summary_text += "▸ OVERALL UNIFORMITY SCORE\n"
    summary_text += f"  Score: {summary['overall_uniformity_score']:.1f} / 100\n\n"

    summary_text += f"Image Size: {metadata['image_size'][0]} × {metadata['image_size'][1]}\n"
    summary_text += f"Bit Depth: {metadata['bit_depth']}-bit\n"
    summary_text += f"Corner Size: {metadata['corner_size_pixels']} pixels ({metadata['corner_size_percent']}%)"

    # Display text
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

