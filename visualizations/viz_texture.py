# visualizations/viz_texture.py
"""
Texture Analysis Visualization Module.

Creates Imatest-style visualizations for texture/spilled coins analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from typing import Dict, Any


def create_texture_results_visualization(kpi_results: Dict[str, Any], output_path: str):
    """
    Create comprehensive texture analysis visualization.
    
    Shows:
    - MTF curves (linear and log frequency)
    - PSD plots (signal, noise, signal+noise)
    - Polar MTF plots (MTF50, MTF20, MTF10)
    - Acutance/SQF summary
    
    Args:
        kpi_results: Dictionary of KPI results from texture processor
        output_path: Path to save visualization
    """
    # Extract data
    mtf_data = kpi_results.get('texture_mtf', {})
    acutance_data = kpi_results.get('texture_acutance', {})
    blur_data = kpi_results.get('texture_blur', {})
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35,
                  height_ratios=[1, 1, 0.8])
    
    # Title
    fig.suptitle('Texture Analysis - Spilled Coins / Dead Leaves', 
                 fontsize=16, fontweight='bold')
    
    # 1. MTF Curve (Linear Frequency)
    ax1 = fig.add_subplot(gs[0, 0])
    _plot_mtf_curve(ax1, mtf_data, log_scale=False)
    
    # 2. MTF Curve (Log Frequency)
    ax2 = fig.add_subplot(gs[0, 1])
    _plot_mtf_curve(ax2, mtf_data, log_scale=True)
    
    # 3. PSD Plots
    ax3 = fig.add_subplot(gs[0, 2])
    _plot_psd(ax3, mtf_data)
    
    # 4. Weighted MTF (CSF)
    ax4 = fig.add_subplot(gs[1, 0])
    _plot_weighted_mtf(ax4, acutance_data)
    
    # 5. Quality Grade Gauge
    ax5 = fig.add_subplot(gs[1, 1])
    _plot_quality_gauge(ax5, acutance_data)

    # 6. Acutance/SQF Summary (Visual Bar Chart)
    ax6 = fig.add_subplot(gs[1, 2])
    _plot_acutance_summary(ax6, acutance_data, blur_data)
    
    # 7-9. Summary Text
    ax7 = fig.add_subplot(gs[2, :])
    _plot_summary_text(ax7, mtf_data, acutance_data, blur_data)
    
    # Save
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[VIZ] Saved texture visualization: {output_path}")


def _plot_mtf_curve(ax, mtf_data: Dict, log_scale: bool = False):
    """Plot MTF curve."""
    mtf_curve = mtf_data.get('mtf_curve', {})
    frequencies = np.array(mtf_curve.get('frequencies', []))
    mtf_values = np.array(mtf_curve.get('mtf_values', []))
    
    if len(frequencies) == 0:
        ax.text(0.5, 0.5, 'No MTF data', ha='center', va='center')
        ax.set_title('MTF Curve')
        return
    
    # Plot MTF curve
    ax.plot(frequencies, mtf_values, 'b-', linewidth=2, label='Texture MTF')
    
    # Add MTF50, MTF20 lines
    mtf50 = mtf_data.get('mtf50', 0)
    mtf20 = mtf_data.get('mtf20', 0)
    
    if mtf50 > 0:
        ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='MTF50')
        ax.axvline(x=mtf50, color='r', linestyle='--', alpha=0.5)
    
    if mtf20 > 0:
        ax.axhline(y=0.2, color='orange', linestyle='--', alpha=0.5, label='MTF20')
        ax.axvline(x=mtf20, color='orange', linestyle='--', alpha=0.5)
    
    # Formatting
    if log_scale:
        ax.set_xscale('log')
        ax.set_title('MTF Curve (Log Frequency)')
        ax.set_xlabel('Spatial Frequency (cycles/pixel, log scale)')
    else:
        ax.set_title('MTF Curve (Linear Frequency)')
        ax.set_xlabel('Spatial Frequency (cycles/pixel)')
    
    ax.set_ylabel('MTF')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def _plot_psd(ax, mtf_data: Dict):
    """Plot Power Spectral Density."""
    psd_data = mtf_data.get('psd_data', {})
    frequencies = np.array(psd_data.get('frequencies', []))
    psd_signal_noise = np.array(psd_data.get('psd_signal_noise', []))
    psd_noise = np.array(psd_data.get('psd_noise', []))
    psd_signal = np.array(psd_data.get('psd_signal', []))
    
    if len(frequencies) == 0:
        ax.text(0.5, 0.5, 'No PSD data', ha='center', va='center')
        ax.set_title('Power Spectral Density')
        return
    
    # Plot PSD curves (log scale)
    ax.loglog(frequencies[1:], psd_signal_noise[1:], 'b-', linewidth=2, label='Signal + Noise', alpha=0.7)
    ax.loglog(frequencies[1:], psd_noise[1:], 'r--', linewidth=1.5, label='Noise', alpha=0.7)
    ax.loglog(frequencies[1:], psd_signal[1:], 'g-', linewidth=2, label='Signal', alpha=0.7)
    
    ax.set_title('Power Spectral Density')
    ax.set_xlabel('Spatial Frequency (cycles/pixel)')
    ax.set_ylabel('PSD')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=8)


def _plot_weighted_mtf(ax, acutance_data: Dict):
    """Plot weighted MTF with CSF."""
    weighted_mtf_data = acutance_data.get('weighted_mtf', {})
    frequencies = np.array(weighted_mtf_data.get('frequencies', []))
    weighted_mtf = np.array(weighted_mtf_data.get('weighted_mtf', []))
    csf_weights = np.array(weighted_mtf_data.get('csf_weights', []))
    
    if len(frequencies) == 0:
        ax.text(0.5, 0.5, 'No weighted MTF data', ha='center', va='center')
        ax.set_title('Weighted MTF (CSF)')
        return
    
    # Plot weighted MTF and CSF
    ax.plot(frequencies, weighted_mtf, 'b-', linewidth=2, label='Weighted MTF')
    ax.plot(frequencies, csf_weights, 'r--', linewidth=1.5, label='CSF Weights', alpha=0.7)
    
    ax.set_title('Weighted MTF (CSF)')
    ax.set_xlabel('Spatial Frequency (cycles/pixel)')
    ax.set_ylabel('Value')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def _plot_mtf_metrics(ax, mtf_data: Dict):
    """Plot MTF metrics as bar chart."""
    mtf50 = mtf_data.get('mtf50', 0)
    mtf20 = mtf_data.get('mtf20', 0)
    mtf10 = mtf_data.get('mtf10', 0)

    metrics = ['MTF50', 'MTF20', 'MTF10']
    values = [mtf50, mtf20, mtf10]
    colors = ['#2E86AB', '#A23B72', '#F18F01']

    bars = ax.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black')

    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_title('MTF Metrics')
    ax.set_ylabel('Spatial Frequency (cycles/pixel)')
    ax.grid(True, alpha=0.3, axis='y')


def _plot_quality_gauge(ax, acutance_data: Dict):
    """
    Plot a quality gauge/meter showing SQF grade visually.

    Creates a semi-circular gauge with color-coded quality zones
    matching the Popular Photography scale.
    """
    sqf = acutance_data.get('sqf', 0)
    acutance = acutance_data.get('acutance', 0)

    # Clear axis
    ax.clear()
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.2, 1.2)
    ax.set_aspect('equal')
    ax.axis('off')

    # Define quality zones (SQF scale)
    zones = [
        (0, 49, 'F', '#B71C1C', 'Very Poor'),
        (49, 59, 'D', '#C62828', 'Poor'),
        (59, 69, 'C', '#E64A19', 'Below Avg'),
        (69, 79, 'C+', '#F57C00', 'Average'),
        (79, 84, 'B', '#9E9D24', 'Above Avg'),
        (84, 89, 'B+', '#7CB342', 'Good'),
        (89, 94, 'A', '#43A047', 'Very Good'),
        (94, 110, 'A+', '#2E7D32', 'Excellent'),
    ]

    # Draw gauge zones
    from matplotlib.patches import Wedge
    import matplotlib.patches as mpatches

    total_range = 110  # Max SQF value for gauge
    start_angle = 180
    end_angle = 0
    total_angle = start_angle - end_angle

    for zone_min, zone_max, grade, color, desc in zones:
        # Calculate angles
        angle_start = start_angle - (zone_min / total_range) * total_angle
        angle_end = start_angle - (zone_max / total_range) * total_angle

        # Draw wedge
        wedge = Wedge((0, 0), 1.0, angle_end, angle_start,
                     width=0.3, facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.8)
        ax.add_patch(wedge)

        # Add grade label
        mid_angle = (angle_start + angle_end) / 2
        label_radius = 0.85
        label_x = label_radius * np.cos(np.radians(mid_angle))
        label_y = label_radius * np.sin(np.radians(mid_angle))
        ax.text(label_x, label_y, grade, ha='center', va='center',
                fontsize=8, fontweight='bold', color='white',
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.6))

    # Draw needle for current SQF value
    if sqf > 0:
        sqf_clamped = min(sqf, 110)  # Clamp to gauge max
        needle_angle = start_angle - (sqf_clamped / total_range) * total_angle
        needle_rad = np.radians(needle_angle)

        # Needle
        needle_length = 0.7
        needle_x = needle_length * np.cos(needle_rad)
        needle_y = needle_length * np.sin(needle_rad)

        ax.arrow(0, 0, needle_x, needle_y, head_width=0.1, head_length=0.1,
                fc='red', ec='darkred', linewidth=3, zorder=10)

        # Center circle
        center_circle = plt.Circle((0, 0), 0.08, color='darkred', zorder=11)
        ax.add_patch(center_circle)

    # Add value text
    if sqf > 0:
        ax.text(0, -0.1, f'SQF: {sqf:.2f}', ha='center', va='top',
                fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='black', linewidth=2))

    # Add acutance value
    ax.text(0, 0.3, f'Acutance: {acutance:.4f}', ha='center', va='center',
            fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

    # Title
    ax.set_title('Quality Grade Gauge', fontsize=12, fontweight='bold', pad=10)

    # Add scale markers
    for sqf_val in [0, 25, 50, 75, 100]:
        angle = start_angle - (sqf_val / total_range) * total_angle
        angle_rad = np.radians(angle)

        # Tick mark
        tick_start = 0.7
        tick_end = 0.75
        x1 = tick_start * np.cos(angle_rad)
        y1 = tick_start * np.sin(angle_rad)
        x2 = tick_end * np.cos(angle_rad)
        y2 = tick_end * np.sin(angle_rad)
        ax.plot([x1, x2], [y1, y2], 'k-', linewidth=2)

        # Label
        label_radius = 0.6
        label_x = label_radius * np.cos(angle_rad)
        label_y = label_radius * np.sin(angle_rad)
        ax.text(label_x, label_y, str(sqf_val), ha='center', va='center',
                fontsize=8, fontweight='bold')


def _plot_acutance_summary(ax, acutance_data: Dict, blur_data: Dict):
    """
    Plot acutance and SQF summary with visual quality representation.

    Based on Imatest standards:
    - SQF change of 5 ≈ 1 JND (Just Noticeable Difference)
    - Acutance OM change of 0.02 (2%) ≈ 1 JND
    - Popular Photography scale: A+ (94-100), A (89-94), B+ (84-89), etc.

    Creates a visual bar chart with color-coded quality grades.
    """
    acutance = acutance_data.get('acutance', 0)
    sqf = acutance_data.get('sqf', 0)
    blur = blur_data.get('blur', 0)

    # Determine quality grade based on SQF
    def get_sqf_grade(sqf_val):
        if sqf_val >= 94:
            return 'A+', '#2E7D32', 'Excellent'  # Dark green
        elif sqf_val >= 89:
            return 'A', '#43A047', 'Very Good'   # Green
        elif sqf_val >= 84:
            return 'B+', '#7CB342', 'Good'  # Light green
        elif sqf_val >= 79:
            return 'B', '#9E9D24', 'Above Average'   # Yellow-green
        elif sqf_val >= 69:
            return 'C+', '#F57C00', 'Average'  # Orange
        elif sqf_val >= 59:
            return 'C', '#E64A19', 'Below Average'   # Deep orange
        elif sqf_val >= 49:
            return 'D', '#C62828', 'Poor'   # Red
        else:
            return 'F', '#B71C1C', 'Very Poor'   # Dark red

    # Get acutance quality level
    def get_acutance_quality(acutance_val):
        if acutance_val > 0.8851:
            return 'Excellent', '#2E7D32'
        elif acutance_val > 0.7:
            return 'Very Good', '#43A047'
        elif acutance_val > 0.5:
            return 'Good', '#7CB342'
        elif acutance_val > 0.3:
            return 'Fair', '#F57C00'
        else:
            return 'Poor', '#C62828'

    # Check for oversharpening
    oversharpening = sqf > 105

    # Create horizontal bar chart
    ax.clear()

    # Prepare data
    metrics = []
    values = []
    colors = []
    labels = []

    # Acutance
    acutance_quality, acutance_color = get_acutance_quality(acutance)
    metrics.append('Acutance\n(CPIQ)')
    values.append(acutance)
    colors.append(acutance_color)
    labels.append(f'{acutance:.4f}\n{acutance_quality}')

    # SQF
    if sqf > 0:
        grade, sqf_color, sqf_quality = get_sqf_grade(sqf)
        metrics.append('SQF\n(Kodak)')
        values.append(sqf)
        colors.append(sqf_color if not oversharpening else '#FF6B6B')  # Red if oversharpening
        if oversharpening:
            labels.append(f'{sqf:.2f}\nGrade: {grade}\n⚠ OVERSHARP')
        else:
            labels.append(f'{sqf:.2f}\nGrade: {grade}')

    # Blur (inverted scale for visualization)
    blur_display = 1.0 / (blur + 0.001) if blur > 0 else 0  # Invert so higher is better
    metrics.append('Sharpness\n(1/Blur)')
    values.append(blur_display)
    colors.append('#2196F3')  # Blue
    labels.append(f'{blur_display:.4f}\n(Blur: {blur:.2f})')

    # Create horizontal bars
    y_pos = np.arange(len(metrics))
    bars = ax.barh(y_pos, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for i, (bar, label) in enumerate(zip(bars, labels)):
        width = bar.get_width()
        ax.text(width * 0.5, bar.get_y() + bar.get_height()/2,
                label,
                ha='center', va='center', fontsize=9, fontweight='bold',
                color='white', bbox=dict(boxstyle='round', facecolor='black', alpha=0.6))

    # Formatting
    ax.set_yticks(y_pos)
    ax.set_yticklabels(metrics, fontsize=10, fontweight='bold')
    ax.set_xlabel('Metric Value', fontsize=10, fontweight='bold')
    ax.set_title('Perceptual Quality Metrics', fontsize=12, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')

    # Add quality scale legend
    legend_text = "Quality Scale (SQF):\nA+ (94-100) A (89-94) B+ (84-89)\nB (79-84) C+ (69-79) C (59-69)\nD (49-59) F (<49)"
    ax.text(0.98, 0.02, legend_text, transform=ax.transAxes,
            fontsize=7, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7, edgecolor='black'))

    # Add oversharpening warning if needed
    if oversharpening:
        ax.text(0.5, 0.98, '⚠ OVERSHARPENING DETECTED (SQF > 105)',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                ha='center', va='top', color='red',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8, edgecolor='red', linewidth=2))


def _plot_summary_text(ax, mtf_data: Dict, acutance_data: Dict, blur_data: Dict):
    """
    Plot comprehensive summary text with all metrics and interpretation.

    Follows Imatest presentation standards with detailed metric explanations.
    """
    ax.axis('off')

    # Extract metrics
    mtf50 = mtf_data.get('mtf50', 0)
    mtf20 = mtf_data.get('mtf20', 0)
    mtf10 = mtf_data.get('mtf10', 0)
    gamma = mtf_data.get('gamma', 0.5)
    chart_exponent = mtf_data.get('chart_mtf_exponent', -1.0)

    acutance = acutance_data.get('acutance', 0)
    sqf = acutance_data.get('sqf', 0)
    blur = blur_data.get('blur', 0)

    # Build comprehensive summary (more compact)
    summary_lines = []

    # Header
    summary_lines.append("╔" + "═" * 140 + "╗")
    summary_lines.append("║" + " " * 45 + "TEXTURE ANALYSIS - COMPREHENSIVE SUMMARY" + " " * 55 + "║")
    summary_lines.append("╠" + "═" * 140 + "╣")

    # MTF Metrics Section
    summary_lines.append("║  MTF METRICS (Spatial Frequency Response)" + " " * 97 + "║")
    summary_lines.append(f"║    MTF50: {mtf50:.6f} cycles/pixel  (Frequency where MTF = 50%)" + " " * (140 - 70) + "║")
    summary_lines.append(f"║    MTF20: {mtf20:.6f} cycles/pixel  (Frequency where MTF = 20%)" + " " * (140 - 70) + "║")
    summary_lines.append(f"║    MTF10: {mtf10:.6f} cycles/pixel  (Frequency where MTF = 10%)" + " " * (140 - 70) + "║")

    # Perceptual Metrics Section
    summary_lines.append("║  PERCEPTUAL QUALITY METRICS (Human Visual System Weighted)" + " " * 80 + "║")
    summary_lines.append(f"║    Texture Acutance (CPIQ): {acutance:.6f}" + " " * (140 - 43) + "║")

    # Acutance interpretation
    if acutance > 0.8851:
        acutance_quality = "Excellent (above optimal threshold of 0.8851)"
    elif acutance > 0.7:
        acutance_quality = "Very Good"
    elif acutance > 0.5:
        acutance_quality = "Good"
    elif acutance > 0.3:
        acutance_quality = "Fair"
    else:
        acutance_quality = "Poor"
    summary_lines.append(f"║      → Quality: {acutance_quality}" + " " * (140 - 18 - len(acutance_quality)) + "║")

    summary_lines.append(f"║    Subjective Quality Factor (SQF): {sqf:.4f}" + " " * (140 - 46) + "║")

    # SQF grade
    def get_sqf_grade_desc(sqf_val):
        if sqf_val >= 94:
            return "A+ (Excellent)", "94-100"
        elif sqf_val >= 89:
            return "A (Very Good)", "89-94"
        elif sqf_val >= 84:
            return "B+ (Good)", "84-89"
        elif sqf_val >= 79:
            return "B (Above Average)", "79-84"
        elif sqf_val >= 69:
            return "C+ (Average)", "69-79"
        elif sqf_val >= 59:
            return "C (Below Average)", "59-69"
        elif sqf_val >= 49:
            return "D (Poor)", "49-59"
        else:
            return "F (Very Poor)", "<49"

    grade_desc, grade_range = get_sqf_grade_desc(sqf)
    summary_lines.append(f"║      → Grade: {grade_desc}  (Range: {grade_range})" + " " * (140 - 24 - len(grade_desc) - len(grade_range)) + "║")

    # Oversharpening check
    if sqf > 108:
        summary_lines.append("║      → ⚠ WARNING: Definite oversharpening detected (SQF > 108)" + " " * 75 + "║")
    elif sqf > 105:
        summary_lines.append("║      → ⚠ WARNING: Possible oversharpening (SQF > 105)" + " " * 83 + "║")

    summary_lines.append(f"║    Texture Blur: {blur:.6f}  (Inverse of acutance; lower is sharper)" + " " * (140 - 73) + "║")

    # Analysis Parameters Section
    summary_lines.append("║  ANALYSIS PARAMETERS" + " " * 119 + "║")
    summary_lines.append(f"║    Gamma: {gamma:.2f}  |  Chart MTF Exponent: {chart_exponent:.2f}  |  Method: PSD with noise subtraction" + " " * (140 - 96) + "║")

    # Interpretation Guide (more compact)
    summary_lines.append("║  INTERPRETATION GUIDE" + " " * 118 + "║")
    summary_lines.append("║    JND: SQF Δ5 ≈ 1 JND  |  Acutance Δ0.02 ≈ 1 JND  |  MTF50 = primary sharpness indicator  |  MTF peak > 1.4 = oversharpening" + " " * (140 - 133) + "║")
    summary_lines.append("║    Standards: Acutance (IEEE CPIQ)  |  SQF (Kodak/Pop Photo)  |  Texture MTF (ISO 12233:2014)" + " " * (140 - 103) + "║")

    # Footer
    summary_lines.append("╚" + "═" * 140 + "╝")

    # Display text
    summary_text = "\n".join(summary_lines)
    ax.text(0.5, 0.5, summary_text, fontsize=7.5, family='monospace',
            verticalalignment='center', horizontalalignment='center',
            transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='#ffffff',
                     edgecolor='#2196F3', linewidth=2, alpha=0.95, pad=0.8))

    ax.set_title('Comprehensive Analysis Summary', fontsize=12,
                fontweight='bold', loc='center', pad=10)

